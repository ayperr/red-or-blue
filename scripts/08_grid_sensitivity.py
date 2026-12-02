"""Step 8: does model selection depend on the edges of the hyper-parameter grids?
Every tuned model in step 2 chose a value at the edge of its grid (Ridge alpha 1000, Lasso
alpha 0.003, GAM lam 60, LightGBM at its most regularized corner). This repeats the 2022
backtest with grids extended past those edges. 2022 data only; 2026 is never loaded.

    python scripts/08_grid_sensitivity.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from redorblue import config as C, evaluate, models  # noqa: E402
from redorblue.features import FEATURES  # noqa: E402

panel = pd.read_csv(C.PROCESSED / "panel_2010_2022.csv", dtype={"county_fips": str})
tr = panel[panel.year.isin(C.TRAIN_YEARS_BACKTEST)].reset_index(drop=True)
va = panel[panel.year == C.BACKTEST_YEAR].reset_index(drop=True)
sel = json.loads((C.MODELS / "selected_model.json").read_text())

ridge = models.SkWrapper("Ridge", models._make_ridge, [{"alpha": a} for a in (100, 1000, 1e4, 1e5, 1e6)], FEATURES)
lasso = models.SkWrapper("Lasso", models._make_lasso, [{"alpha": a} for a in (1e-3, 3e-3, 1e-2, 3e-2, 1e-1)], FEATURES)
gam = models.GAM(FEATURES, lams=(60, 600, 6000))
lgb_grid = [{"n": n, "leaves": l, "mcs": m, "seed": C.SEED}
            for n in (50, 100, 150, 300) for l in (3, 7) for m in (100, 200, 400, 800)]
lgbm = models.SkWrapper("LightGBM", models._make_lgbm, lgb_grid, FEATURES, interact=False)

rows = {}
for m in (ridge, lasso, gam, lgbm):
    r = evaluate.run(m, tr, va)["summary"]
    rows[r["model"]] = {"params": r["params"], "mae_2022": r["margin_mae_pp"]}
best_lin = min(("Ridge", "Lasso"), key=lambda k: rows[k]["mae_2022"])
best_nl = min(("GAM", "LightGBM"), key=lambda k: rows[k]["mae_2022"])
gain = 1 - rows[best_nl]["mae_2022"] / rows[best_lin]["mae_2022"]
out = {"extended_grid_results_2022": rows, "best_linear": best_lin, "best_nonlinear": best_nl,
       "nonlinear_gain_vs_linear": gain,
       "selection_with_extended_grids": best_nl if gain >= C.NONLINEAR_MIN_GAIN else best_lin,
       "selection_frozen": sel["selected_model"]}
(C.TABLES / "grid_sensitivity_2022.json").write_text(json.dumps(out, indent=2, default=str))
print(json.dumps(out, indent=2, default=str))
