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
(C.TABLES / "posthoc_2026.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
