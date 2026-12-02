"""Step 7: sensitivity to the data corrections found by the independent code audit (Dec 2).

The frozen pipeline (steps 2-3) trained and selected on Heideman targets that include two
December runoffs (GA 2022, LA 2014) and two contests that were not D-vs-R (ME 2018, where an
independent won; FL 2010, 31% independent). This script repeats the WHOLE procedure on corrected
data with the same pre-registered rules: experiments and selection on the 2022 backtest, then one
2026 test. None of these corrections uses 2026 information. The primary result stays the
frozen one; this shows whether the verdict depends on the data errors.

    python scripts/07_audit_corrected_rerun.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from redorblue import config as C, evaluate, features, metrics as M, models  # noqa: E402
from redorblue.features import FEATURES  # noqa: E402

panel, log = features.build_panel(include_2026=True, corrected=True)
makers = {"Ridge": models.ridge, "Lasso": models.lasso, "GAM": models.GAM, "LightGBM": models.lgbm}

# ---- backtest + selection (same rules as step 2)
tr = panel[panel.year.isin(C.TRAIN_YEARS_BACKTEST)].reset_index(drop=True)
va = panel[panel.year == C.BACKTEST_YEAR].reset_index(drop=True)
bt = {"B1": evaluate.run(models.Persistence(), tr, va), "B2": evaluate.run(models.UniformMidtermSwing(), tr, va)}
for name in ("Ridge", "Lasso", "GAM", "LightGBM"):
    bt[name] = evaluate.run(makers[name](FEATURES), tr, va)
mae = {k: v["summary"]["margin_mae_pp"] for k, v in bt.items()}
best_lin = min(("Ridge", "Lasso"), key=mae.get)
best_nl = min(("GAM", "LightGBM"), key=mae.get)
selected = best_nl if 1 - mae[best_nl] / mae[best_lin] >= C.NONLINEAR_MIN_GAIN else best_lin
groups = {"no_acs": [f for f in FEATURES if f not in C.ACS_FEATURES],
          "no_history": [f for f in FEATURES if f not in ("sen_dev_rel", "has_sen_dev", "pres_trend")]}
abl = {g: evaluate.run(makers[selected](f), tr, va)["summary"]["margin_mae_pp"] for g, f in groups.items()}
feats = FEATURES
for g in ("no_history", "no_acs"):          # drop every group whose removal does not raise MAE
    if abl[g] <= mae[selected]:
        feats = [f for f in feats if f in groups[g]]

# ---- 2026 test (same rules as step 3)
trf = panel[panel.year.isin(C.TRAIN_YEARS_FINAL)].reset_index(drop=True)
te = panel[panel.year == C.TEST_YEAR].reset_index(drop=True)
t_b1 = evaluate.run(models.Persistence(), trf, te)
t_b2 = evaluate.run(models.UniformMidtermSwing(), trf, te)
t_s = evaluate.run(makers[selected](feats), trf, te)
boot = M.cluster_bootstrap_gain(te, t_s["yhat"], t_b2["yhat"])
checks = {
    "mae_gain_vs_B2_at_least_10pct": boot["rel_gain"] >= C.MIN_REL_MAE_GAIN,
    "precision_at_50_lift_vs_B2": t_s["summary"]["precision_at_50"] > t_b2["summary"]["precision_at_50"],
    "bootstrap_ci_excludes_zero_vs_B2": boot["mae_diff_ci"][0] > 0,
}
out = {
    "corrections": ["GA 2022: December runoff replaced by November general (MEDSL)",
                    "LA 2014: December runoff dropped", "ME 2018 and FL 2010: third-party share > 30%, dropped"],
    "rows_by_year": log["rows_by_year"],
    "backtest_2022_mae": mae,
    "selected_model": selected, "selected_features": feats, "ablation_mae": abl,
    "test_2026": {
        "B1_mae": t_b1["summary"]["margin_mae_pp"], "B2_mae": t_b2["summary"]["margin_mae_pp"],
        "selected_mae": t_s["summary"]["margin_mae_pp"],
        "B2_precision_at_50": t_b2["summary"]["precision_at_50"],
        "selected_precision_at_50": t_s["summary"]["precision_at_50"],
        "selected_coverage_80": t_s["summary"]["coverage_80"],
        "bootstrap_vs_B2": boot, "rejection_checks": checks,
        "verdict": "ACCEPT" if all(checks.values()) else "REJECT",
    },
}
(C.TABLES / "audit_corrected_rerun.json").write_text(json.dumps(out, indent=2, default=float))
print(json.dumps(out, indent=2, default=float))
