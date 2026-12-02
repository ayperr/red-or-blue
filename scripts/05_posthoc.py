"""Step 5 (POST-HOC, exploratory): two diagnoses of the 2026 failure.
These variants were designed AFTER seeing 2026 results. They are reported to explain
the failure and plan the next version; they are NOT eligible for selection and do
not change the 2026 verdict.

  P1  Inflation-safe income: replace nominal log income (ACS dollars of each release
      year, standardized drift 1.2 in 2026) with its within-year percentile rank.
      Checked on the 2022 backtest first, then on 2026.
  P2  Statewide result known: how good would each system be if the desk also had the
      true statewide two-party result (an upper bound for adding state polls). Each
      state's forecasts are shifted so the vote-weighted statewide share is exact
      (corrected after the independent audit; the first version removed each state's
      unweighted mean county error, which is optimistic, and is kept for reference).

  P3  Realistic statewide estimate: anchor each system to the true statewide result plus a
      simulated polling error (SD 4 and 6 margin points; 500 draws), weighting counties by
      their 2024 presidential vote as the desk could. Scored on margin MAE and precision@50.

    python scripts/05_posthoc.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from redorblue import config as C, features, metrics as M, models  # noqa: E402
from redorblue.models import predict_share  # noqa: E402

sel = json.loads((C.MODELS / "selected_model.json").read_text())
F = sel["selected_features"]
panel, _ = features.build_panel(include_2026=True)
panel["income_rank"] = panel.groupby("year").log_income.rank(pct=True)
F_rank = [("income_rank" if f == "log_income" else f) for f in F]

out = {}
for label, tr_years, te_year in [("backtest_2022", C.TRAIN_YEARS_BACKTEST, 2022),
                                 ("test_2026", C.TRAIN_YEARS_FINAL, 2026)]:
    tr = panel[panel.year.isin(tr_years)].reset_index(drop=True)
    te = panel[panel.year == te_year].reset_index(drop=True)
    b2 = predict_share(models.UniformMidtermSwing().fit(tr), te)
    base = predict_share(models.lgbm(F).fit(tr), te)
    fix = predict_share(models.lgbm(F_rank).fit(tr), te)
    out[label] = {"mae_B2": M.margin_mae(te.share, b2),
                  "mae_selected_nominal_income": M.margin_mae(te.share, base),
                  "mae_P1_income_rank": M.margin_mae(te.share, fix)}
    if te_year == 2026:
        # P2: replace each system's statewide level with the true statewide result
        def state_adjusted(yhat):
            e = yhat - te.share.to_numpy()
            return yhat - pd.Series(e).groupby(te.state_po.to_numpy()).transform("mean").to_numpy()
        out["P2_statewide_known_2026"] = {
            "mae_B1_plus_state": M.margin_mae(te.share, M.statewide_known(te, te.pres_prev.to_numpy())),
            "mae_B2_plus_state": M.margin_mae(te.share, M.statewide_known(te, b2)),
            "mae_selected_plus_state": M.margin_mae(te.share, M.statewide_known(te, base)),
            "mae_P1_plus_state": M.margin_mae(te.share, M.statewide_known(te, fix)),
        }
        out["P2_reference_county_mean_shift_2026"] = {
            "mae_B2": M.margin_mae(te.share, state_adjusted(b2)),
            "mae_selected": M.margin_mae(te.share, state_adjusted(base)),
        }
# ---- P3: realistic statewide estimate (simulated polling error)
from redorblue import evaluate  # noqa: E402
tr = panel[panel.year.isin(C.TRAIN_YEARS_FINAL)].reset_index(drop=True)
te = panel[panel.year == 2026].reset_index(drop=True)
w2 = (te.dem_votes + te.rep_votes).to_numpy()
truth = {s: float(np.average(g.share, weights=w2[g.index])) for s, g in te.groupby("state_po")}
ev = M.event(te)
rng = np.random.default_rng(C.SEED)
p3 = {}
for name, mdl in [("B2", models.UniformMidtermSwing()), ("selected", models.lgbm(F))]:
    r = evaluate.run(mdl, tr, te)
    yhat, tau = r["yhat"], float(np.quantile(np.abs(tr.swing), C.LARGE_SWING_QUANTILE))
    resid = evaluate.loyo_residuals_within_state(mdl, tr)
    qw = float(np.quantile(np.abs(resid), C.INTERVAL_LEVEL))
    res = {}
    for sd in (0, 4, 6):
        maes, precs, covs = [], [], []
        for _ in range(1 if sd == 0 else 500):
            est = {s: v + rng.normal(0, sd / 200) for s, v in truth.items()}
            ya = M.anchor_to_states(te, yhat, est)
            pe = M.event_probability(te, ya, resid, tau)   # within-state residuals
            maes.append(M.margin_mae(te.share, ya))
            precs.append(M.precision_at_k(pe, ev)[0])
            covs.append(M.coverage(te.share, ya, qw))
        res[f"poll_sd_{sd}"] = {"mae_mean": float(np.mean(maes)), "mae_p10_p90": [float(np.quantile(maes, .1)), float(np.quantile(maes, .9))],
                                "precision_at_50_mean": float(np.mean(precs)),
                                "precision_at_50_p10_p90": [float(np.quantile(precs, .1)), float(np.quantile(precs, .9))],
                                "anchored_interval_halfwidth_margin_pp": 200 * qw,
                                "anchored_interval_coverage_80_mean": float(np.mean(covs))}
    p3[name] = res
out["P3_statewide_estimate_with_poll_error_2026"] = p3
(C.TABLES / "posthoc_2026.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
