"""Step 9: how stable is the model choice? (2026 is never loaded.)

(a) Leave-one-midterm-out selection: for each of 2014, 2018, 2022 as the validation year, train
    on the other two (same features, grids and rules as step 2) and record which model wins.
(b) Uncertainty of the 2022 selection gain: state-clustered bootstrap of LightGBM vs Ridge on
    the 2022 backtest (train 2014 + 2018), as used for the frozen choice.
(c) The president's-party sign is +1 in only one training year (2018), so in the backtest the
    models see a Republican-president midterm exactly once: we report that count.

    python scripts/09_selection_stability.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from redorblue import config as C, evaluate, metrics as M, models  # noqa: E402
from redorblue.features import FEATURES  # noqa: E402

panel = pd.read_csv(C.PROCESSED / "panel_2010_2022.csv", dtype={"county_fips": str})
years = [2014, 2018, 2022]
folds = {}
for v in years:
    tr = panel[panel.year.isin([y for y in years if y != v])].reset_index(drop=True)
    va = panel[panel.year == v].reset_index(drop=True)
    res = {"B1": evaluate.run(models.Persistence(), tr, va), "B2": evaluate.run(models.UniformMidtermSwing(), tr, va),
           "Ridge": evaluate.run(models.ridge(FEATURES), tr, va), "LightGBM": evaluate.run(models.lgbm(FEATURES), tr, va)}
    mae = {k: r["summary"]["margin_mae_pp"] for k, r in res.items()}
    gain = 1 - mae["LightGBM"] / mae["Ridge"]
    folds[str(v)] = {"mae": mae, "lightgbm_gain_vs_ridge": gain,
                     "rule_selects": "LightGBM" if gain >= C.NONLINEAR_MIN_GAIN else "Ridge",
                     "best_overall": min(mae, key=mae.get),
                     "train_years": [y for y in years if y != v],
                     "republican_president_midterms_in_training": int(sum(C.PRESIDENT_SIGN[y] == 1 for y in years if y != v))}

tr = panel[panel.year.isin(C.TRAIN_YEARS_BACKTEST)].reset_index(drop=True)
va = panel[panel.year == C.BACKTEST_YEAR].reset_index(drop=True)
y_l = evaluate.run(models.lgbm(FEATURES), tr, va)["yhat"]
y_r = evaluate.run(models.ridge(FEATURES), tr, va)["yhat"]
boot = M.cluster_bootstrap_gain(va, y_l, y_r)
out = {"leave_one_midterm_out": folds, "bootstrap_2022_lightgbm_vs_ridge": boot,
       "note": "sign = +1 (Republican president) only in 2018 among training years 2014-2022"}
(C.TABLES / "selection_stability.json").write_text(json.dumps(out, indent=2, default=float))
print(json.dumps(out, indent=2, default=float))
