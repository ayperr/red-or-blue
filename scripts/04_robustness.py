"""Step 4: robustness, sensitivity and failure diagnostics for the 2026 test.
None of these results were used to choose or change the model.

    python scripts/04_robustness.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from redorblue import config as C, features, ingest, metrics as M, models  # noqa: E402
from redorblue.models import predict_share  # noqa: E402

sel = json.loads((C.MODELS / "selected_model.json").read_text())
F = sel["selected_features"]
panel, _ = features.build_panel(include_2026=True)
test = panel[panel.year == 2026].reset_index(drop=True)
train = panel[panel.year.isin(C.TRAIN_YEARS_FINAL)].reset_index(drop=True)


def fit_pred(tr, te, seed=C.SEED):
    m = models.lgbm(F, seed=seed).fit(tr)
    b2 = models.UniformMidtermSwing().fit(tr)
    return predict_share(m, te), predict_share(b2, te)


def gain(te, ys, yb):
    return 1 - np.mean(np.abs(ys - te.share)) / np.mean(np.abs(yb - te.share))


ys, yb = fit_pred(train, test)
yb1 = test.pres_prev.to_numpy()
rows = []


def add(test_name, subset_desc, te, y_s, y_b):
    rows.append({"test": test_name, "variant": subset_desc, "n": len(te),
                 "mae_selected": M.margin_mae(te.share, y_s), "mae_B2": M.margin_mae(te.share, y_b),
                 "rel_gain_vs_B2": gain(te, y_s, y_b)})


add("main result", "all 12 states, train 2014-2022", test, ys, yb)

# 1. leave one state out
for st in sorted(test.state_po.unique()):
    k = (test.state_po != st).to_numpy()
    add("leave one state out", f"without {st}", test[k], ys[k], yb[k])

# 2. data-quality subsets
k = ~test.state_po.isin(C.SPECIAL_2026).to_numpy()
add("special elections", "exclude FL and OH specials", test[k], ys[k], yb[k])
k = ~test.incomplete_count.to_numpy()
add("unofficial counts", "exclude counties still counting in snapshot", test[k], ys[k], yb[k])
k = (test.log_pres_votes >= np.log(2000)).to_numpy()
add("small counties", "exclude counties < 2,000 presidential votes", test[k], ys[k], yb[k])

# 3. training window
for yrs in ([2018, 2022], [2010, 2014, 2018, 2022]):
    tr = panel[panel.year.isin(yrs)].reset_index(drop=True)
    a, b = fit_pred(tr, test)
    note = " (2010 uses ACS 2009: leak flag)" if 2010 in yrs else ""
    add("training window", f"train {yrs[0]}-{yrs[-1]}{note}", test, a, b)

# 4. seed stability
seed_mae = []
for sd in (1, 2, 3, 4, 5):
    a, b = fit_pred(train, test, seed=sd)
    seed_mae.append(M.margin_mae(test.share, a))
    add("random seed", f"LightGBM seed {sd}", test, a, b)

# 4b. watchlist precision@50 across seeds, scored exactly as in the evaluation contract
from redorblue import evaluate  # noqa: E402
seed_p50 = []
for sd in (C.SEED, 1, 2, 3, 4, 5):
    r = evaluate.run(models.lgbm(F, seed=sd), train, test)
    seed_p50.append({"seed": sd, "margin_mae": r["summary"]["margin_mae_pp"], "precision_at_50": r["summary"]["precision_at_50"]})
pd.DataFrame(seed_p50).round(4).to_csv(C.TABLES / "robustness_seed_precision.csv", index=False)

# 5. vote-weighted error (populous counties matter more to a newsroom audience)
w = np.exp(test.log_pres_votes.to_numpy())
rows.append({"test": "weighting", "variant": "vote-weighted MAE", "n": len(test),
             "mae_selected": float(200 * np.average(np.abs(ys - test.share), weights=w)),
             "mae_B2": float(200 * np.average(np.abs(yb - test.share), weights=w)),
             "rel_gain_vs_B2": float(1 - np.average(np.abs(ys - test.share), weights=w)
                                     / np.average(np.abs(yb - test.share), weights=w))})

rob = pd.DataFrame(rows)
rob.round(4).to_csv(C.TABLES / "robustness_2026.csv", index=False)
print(rob.round(3).to_string(index=False))

# 6. failure diagnostic: did the county pattern of the swing change?
t = test.assign(pred_swing=ys - test.pres_prev, b2_swing=yb - test.pres_prev)
t["education_tercile"] = pd.qcut(t.pct_ba_plus, 3, labels=["low BA+", "mid BA+", "high BA+"])
hist = train.assign(education_tercile=pd.qcut(train.pct_ba_plus, 3, labels=["low BA+", "mid BA+", "high BA+"]))
pat = []
for yr, g in pd.concat([hist, t]).groupby("year"):
    s = g.groupby("education_tercile", observed=True).swing.mean() * 200
    pat.append({"year": int(yr), **{f"swing_{k}": round(v, 2) for k, v in s.items()},
                "president_sign": C.PRESIDENT_SIGN[int(yr)]})
pred_pat = t.groupby("education_tercile", observed=True).pred_swing.mean() * 200
pat.append({"year": "2026 predicted", **{f"swing_{k}": round(v, 2) for k, v in pred_pat.items()}})
pd.DataFrame(pat).to_csv(C.TABLES / "diagnostic_swing_by_education.csv", index=False)

# within-state ranking skill: does the model order counties' swings correctly inside a state?
rho = []
for st, g in t.groupby("state_po"):
    r_sel = spearmanr(g.pred_swing, g.swing).statistic
    rho.append({"state": st, "spearman_selected": round(float(r_sel), 3)})
pd.DataFrame(rho).to_csv(C.TABLES / "diagnostic_within_state_rank.csv", index=False)

# yearly average swing (signed, margin points) in the panel
yr = panel.groupby("year").swing.agg(lambda s: 200 * s.mean()).round(2).rename("mean_signed_swing_margin_pts")
yr.to_csv(C.TABLES / "diagnostic_mean_swing_by_year.csv")
# out-of-range features in 2026, by feature
lo_q, hi_q = train[F].quantile(0.01), train[F].quantile(0.99)
oor = ((test[F] < lo_q) | (test[F] > hi_q))
pd.DataFrame({"counties_out_of_range": oor.sum(), "any_feature": oor.any(axis=1).sum()}).to_csv(
    C.TABLES / "diagnostic_out_of_range_by_feature.csv")

# watchlist misses: which listed counties did not have the event, for the model and B2
pred = pd.read_csv(C.PREDICTIONS / "forecast_2026_senate_counties.csv", dtype={"county_fips": str})
ws = pred[pred.on_watchlist]
miss = ws[~ws.event_flip_or_large_swing].assign(
    actual_margin=lambda d: (200 * d.actual_dem_share - 100).round(1),
    forecast_margin=lambda d: (200 * d.forecast_dem_share - 100).round(1),
    swing_vs_2024=lambda d: (200 * (d.actual_dem_share - d.pres_2024_dem_share)).round(1))
miss[["county", "state", "pres_2024_dem_share", "forecast_margin", "actual_margin", "swing_vs_2024",
      "flag_incomplete_count", "special_election"]].to_csv(C.TABLES / "diagnostic_watchlist_misses_selected.csv", index=False)

# 7. feature drift 2026 vs training (standardized mean difference)
drift = pd.DataFrame({
    "feature": F,
    "train_mean": [train[f].mean() for f in F],
    "test_mean": [test[f].mean() for f in F],
    "smd": [(test[f].mean() - train[f].mean()) / train[f].std() for f in F],
}).round(3)
drift.to_csv(C.TABLES / "diagnostic_feature_drift.csv", index=False)

# 8. data-source sensitivity: 2022 backtest scored against MEDSL instead of Heideman
bt_train = panel[panel.year.isin(C.TRAIN_YEARS_BACKTEST)].reset_index(drop=True)
val = panel[panel.year == 2022].reset_index(drop=True)
x = ingest.medsl_crosscheck(ingest.senate_shares(ingest.load_heideman()))
v = val.merge(x[["county_fips", "share_medsl"]], on="county_fips")
yv, ybv = fit_pred(bt_train, v)
src = {"n": len(v),
       "mae_selected_vs_heideman": M.margin_mae(v.share, yv),
       "mae_selected_vs_medsl": M.margin_mae(v.share_medsl, yv),
       "mae_B2_vs_medsl": M.margin_mae(v.share_medsl, ybv)}

summary = {
    "leave_one_state_out_rel_gain_range": [float(rob[rob.test == "leave one state out"].rel_gain_vs_B2.min()),
                                           float(rob[rob.test == "leave one state out"].rel_gain_vs_B2.max())],
    "states_where_selected_beats_B2": [r["variant"] for r in rows if False],
    "seed_mae_range": [min(seed_mae), max(seed_mae)],
    "median_within_state_spearman": float(pd.DataFrame(rho).spearman_selected.median()),
    "data_source_sensitivity_2022": src,
}
per_state = (test.assign(es=np.abs(ys - test.share), eb=np.abs(yb - test.share))
             .groupby("state_po")[["es", "eb"]].mean())
summary["states_where_selected_beats_B2"] = per_state.index[per_state.es < per_state.eb].tolist()
(C.TABLES / "robustness_summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(json.dumps(summary, indent=2, default=float))
print(pd.DataFrame(pat).to_string(index=False))
print(drift.to_string(index=False))
