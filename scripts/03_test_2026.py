"""Step 3: sealed 2026 test of the frozen model (commit 5bee92b, branch model-freeze-v1).

Refit the selected specification on 2014-2022, predict 2026 Senate results county by
county, and apply the rejection rules fixed in the proposal.

    python scripts/03_test_2026.py
"""
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from redorblue import config as C, evaluate, features, metrics as M, models  # noqa: E402
from redorblue.features import FEATURES  # noqa: E402

C.PREDICTIONS.mkdir(parents=True, exist_ok=True)
sel = json.loads((C.MODELS / "selected_model.json").read_text())
makers = {"Ridge": models.ridge, "Lasso": models.lasso, "GAM": models.GAM, "LightGBM": models.lgbm}

panel, log = features.build_panel(include_2026=True)
train = panel[panel.year.isin(C.TRAIN_YEARS_FINAL)].reset_index(drop=True)
test = panel[panel.year == C.TEST_YEAR].reset_index(drop=True)
print(f"train {len(train)} rows {C.TRAIN_YEARS_FINAL}; test {len(test)} counties in {test.state_po.nunique()} states")

runs = {
    "B1": evaluate.run(models.Persistence(), train, test),
    "B2": evaluate.run(models.UniformMidtermSwing(), train, test),
    "Ridge (all features)": evaluate.run(models.ridge(FEATURES), train, test),
    "Selected": evaluate.run(makers[sel["selected_model"]](sel["selected_features"]), train, test),
}
summ = pd.DataFrame([dict(r["summary"], system=k) for k, r in runs.items()])
for k, r in runs.items():
    d = M.decompose(test, r["yhat"])
    summ.loc[summ.system == k, "state_shock_share_of_mse"] = d["mse_share_state"]
    summ.loc[summ.system == k, "statewide_known_margin_mae_pp"] = M.margin_mae(test.share, M.statewide_known(test, r["yhat"]))
summ.to_csv(C.TABLES / "test_2026_summary.csv", index=False)
print(summ[["system", "margin_mae_pp", "bias_margin_pp", "precision_at_50", "coverage_80",
            "state_shock_share_of_mse", "statewide_known_margin_mae_pp"]].round(3).to_string(index=False))

S, B1, B2 = runs["Selected"], runs["B1"], runs["B2"]
boot_b2 = M.cluster_bootstrap_gain(test, S["yhat"], B2["yhat"])
boot_b1 = M.cluster_bootstrap_gain(test, S["yhat"], B1["yhat"])
p_lo, p_hi = M.wilson(S["summary"]["precision_at_50"], C.WATCHLIST_SIZE)

checks = {
    "mae_gain_vs_B2_at_least_10pct": boot_b2["rel_gain"] >= C.MIN_REL_MAE_GAIN,
    "precision_at_50_lift_vs_B2": S["summary"]["precision_at_50"] > B2["summary"]["precision_at_50"],
    "bootstrap_ci_excludes_zero_vs_B2": boot_b2["mae_diff_ci"][0] > 0,
    "coverage_within_70_90": C.COVERAGE_OK[0] <= S["summary"]["coverage_80"] <= C.COVERAGE_OK[1],
}
verdict = "ACCEPT" if all(checks[k] for k in list(checks)[:3]) else "REJECT"
dec_sel = M.decompose(test, S["yhat"])
dec_b1 = M.decompose(test, B1["yhat"])
results = {
    "n_test_counties": int(len(test)), "n_test_states": int(test.state_po.nunique()),
    "selected_model": sel["selected_model"], "selected_params": S["summary"]["params"],
    "summary": summ.drop(columns=["params"]).astype(object).where(summ.drop(columns=["params"]).notna(), None).to_dict(orient="records"),
    "bootstrap_vs_B2": boot_b2, "bootstrap_vs_B1": boot_b1,
    "precision_at_50_wilson95": [p_lo, p_hi],
    "rejection_checks": checks,
    "verdict_against_preregistered_rules": verdict,
    "decomposition_selected": dec_sel, "decomposition_B1": dec_b1,
    "actual_mean_swing_pp_margin": float(200 * test.swing.mean()),
    "training_mean_abs_swing_pp_margin": float(200 * train.swing.abs().mean()),
}
(C.TABLES / "test_2026_results.json").write_text(json.dumps(results, indent=2, default=float))
print(json.dumps({k: results[k] for k in ("bootstrap_vs_B2", "bootstrap_vs_B1", "rejection_checks",
                                          "verdict_against_preregistered_rules")}, indent=2, default=float))

# ------------------------------------------------------------- predictions file
lo_hi = M.event(test)
q = S["q"]
p01, p99 = train[sel["selected_features"]].quantile(0.01), train[sel["selected_features"]].quantile(0.99)
ood = ((test[sel["selected_features"]] < p01) | (test[sel["selected_features"]] > p99)).any(axis=1)
pred = pd.DataFrame({
    "county_fips": test.county_fips, "county": test.county_name, "state": test.state_po,
    "pres_2024_dem_share": test.pres_prev.round(4),
    "forecast_dem_share": np.round(S["yhat"], 4),
    "interval80_low": np.round(np.clip(S["yhat"] - q, 0, 1), 4),
    "interval80_high": np.round(np.clip(S["yhat"] + q, 0, 1), 4),
    "p_watch_event": np.round(S["p_event"], 3),
    "on_watchlist": np.isin(np.arange(len(test)), S["watchlist_idx"]),
    "actual_dem_share": test.share.round(4),
    "error_margin_pp": np.round(200 * (S["yhat"] - test.share), 2),
    "b1_forecast": np.round(B1["yhat"], 4), "b2_forecast": np.round(B2["yhat"], 4),
    "event_flip_or_large_swing": lo_hi,
    "flag_small_county": test.log_pres_votes < np.log(2000),
    "flag_incomplete_count": test.incomplete_count,
    "flag_out_of_range_features": ood.to_numpy(),
    "special_election": test.state_po.isin(C.SPECIAL_2026),
})
pred.to_csv(C.PREDICTIONS / "forecast_2026_senate_counties.csv", index=False)
pred[pred.on_watchlist].sort_values("p_watch_event", ascending=False).to_csv(
    C.PREDICTIONS / "watchlist_2026_top50.csv", index=False)

# ------------------------------------------------------------- slices
t = test.assign(err_sel=200 * np.abs(S["yhat"] - test.share), err_b1=200 * np.abs(B1["yhat"] - test.share),
                err_b2=200 * np.abs(B2["yhat"] - test.share), bias_sel=200 * (S["yhat"] - test.share))
t["size_quintile"] = pd.qcut(t.log_pres_votes, 5, labels=["Q1 smallest", "Q2", "Q3", "Q4", "Q5 largest"])
t["education_tercile"] = pd.qcut(t.pct_ba_plus, 3, labels=["low BA+", "mid BA+", "high BA+"])
t["partisanship_2024"] = pd.cut(t.pres_prev, [0, .3, .45, .55, .7, 1],
                                labels=["Safe R (<30% D)", "Lean R", "Competitive", "Lean D", "Safe D (>70% D)"])
sl = []
for col in ["state_po", "size_quintile", "education_tercile", "partisanship_2024"]:
    g = t.groupby(col, observed=True).agg(n=("err_sel", "size"), mae_selected=("err_sel", "mean"),
                                         bias_selected=("bias_sel", "mean"),
                                         mae_B1=("err_b1", "mean"), mae_B2=("err_b2", "mean")).reset_index()
    g.insert(0, "slice", col)
    g = g.rename(columns={col: "group"})
    sl.append(g)
pd.concat(sl).round(3).to_csv(C.TABLES / "test_2026_slices.csv", index=False)

# ------------------------------------------------------------- extra evidence tables
bias = pd.DataFrame({k: pd.Series(200 * (r["yhat"] - test.share.to_numpy())).groupby(test.state_po.to_numpy()).mean()
                     for k, r in runs.items()}).round(2)
bias.loc["SD across states"] = bias.std().round(2)
bias.loc["states under-forecasting D"] = (bias.iloc[:-1] < 0).sum()
bias.to_csv(C.TABLES / "test_2026_state_bias_by_system.csv")
flip = (test.share > 0.5) != (test.pres_prev > 0.5)
ev_all = M.event(test)
extra = {
    "event_base_rate": float(ev_all.mean()),
    "flips_R_to_D": int((flip & (test.share > 0.5)).sum()), "flips_D_to_R": int((flip & (test.share <= 0.5)).sum()),
    "precision_at_50_wilson95_by_system": {k: list(M.wilson(r["summary"]["precision_at_50"], C.WATCHLIST_SIZE))
                                           for k, r in runs.items()},
    "selected_watchlist_counties_still_counting": int(test.incomplete_count.to_numpy()[S["watchlist_idx"]].sum()),
    "B2_watchlist_counties_still_counting": int(test.incomplete_count.to_numpy()[B2["watchlist_idx"]].sum()),
    "interval_method": "forecast +/- 80th percentile of |leave-one-year-out residuals| (same width for every county)",
    "event_probability_method": "share of simulated outcomes (forecast + each LOYO residual) that flip vs 2024 winner "
                                "or swing more than the training-years 90th percentile |swing|",
    "tau_training_margin_pts": float(200 * np.quantile(np.abs(train.swing), C.LARGE_SWING_QUANTILE)),
    "large_swing_threshold_2026_margin_pts": float(200 * np.quantile(np.abs(test.swing), C.LARGE_SWING_QUANTILE)),
}
(C.TABLES / "test_2026_extra.json").write_text(json.dumps(extra, indent=2))
if hasattr(S["fitted"].model_, "feature_importances_"):
    bst = S["fitted"].model_.booster_
    names = sel["selected_features"] + ["sign"]
    fi = pd.DataFrame({"feature": names, "split_count": bst.feature_importance("split"),
                       "gain": bst.feature_importance("gain")})
    fi["split_share"] = (fi.split_count / fi.split_count.sum()).round(4)
    fi["gain_share"] = (fi.gain / fi.gain.sum()).round(4)
    fi.sort_values("split_count", ascending=False).to_csv(C.TABLES / "selected_feature_importance.csv", index=False)

# ------------------------------------------------------------- persist final model for the demo
model_bundle = {"model": S["fitted"], "features": sel["selected_features"], "q80": q,
                "resid": S["resid"], "tau": float(np.quantile(np.abs(train.swing), C.LARGE_SWING_QUANTILE)),
                "train_years": C.TRAIN_YEARS_FINAL,
                "b2_mean_outparty_swing": float(runs["B2"]["fitted"].m_),
                "b2_q80": runs["B2"]["q"], "b2_resid": runs["B2"]["resid"],
                "b2_resid_within": (rw_b2 := evaluate.loyo_residuals_within_state(models.UniformMidtermSwing(), train)),
                "b2_q80_within": float(np.quantile(np.abs(rw_b2), C.INTERVAL_LEVEL)),
                "model_resid_within": (rw_m := evaluate.loyo_residuals_within_state(
                    makers[sel["selected_model"]](sel["selected_features"]), train)),
                "model_q80_within": float(np.quantile(np.abs(rw_m), C.INTERVAL_LEVEL)), "feature_p01": p01.to_dict(), "feature_p99": p99.to_dict()}
with open(C.MODELS / "final_model.pkl", "wb") as f:
    pickle.dump(model_bundle, f)
test.to_csv(C.PROCESSED / "features_2026.csv", index=False)
print("wrote predictions, watchlist, slices, final model")
