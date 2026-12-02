"""Step 2: controlled experiments on the 2022 backtest and pre-registered model selection.

Train: 2014 + 2018 midterms. Validate: 2022 midterm. 2026 is never loaded here.
    E1  regularized linear (ridge, lasso) vs baselines B1/B2
    E2  one justified nonlinear comparison (GAM, LightGBM) vs best linear
    E3  feature-group ablation of the selected model
Selection rule (fixed in the proposal): lowest 2022 margin MAE among linear models;
a nonlinear model replaces it only if it is >= 5% better. A feature group is dropped
if removing it does not raise 2022 MAE.

    python scripts/02_backtest_2022.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from redorblue import config as C, evaluate, models  # noqa: E402
from redorblue.features import FEATURES  # noqa: E402

C.MODELS.mkdir(parents=True, exist_ok=True)
panel = pd.read_csv(C.PROCESSED / "panel_2010_2022.csv", dtype={"county_fips": str})
train = panel[panel.year.isin(C.TRAIN_YEARS_BACKTEST)].reset_index(drop=True)
val = panel[panel.year == C.BACKTEST_YEAR].reset_index(drop=True)
print(f"train {len(train)} rows ({C.TRAIN_YEARS_BACKTEST}), validate {len(val)} rows (2022)")

rows = []


def record(exp, model, feats_name, res):
    s = dict(res["summary"])
    s.update({"experiment": exp, "features": feats_name})
    rows.append(s)
    print(f"{exp:4s} {s['model']:28s} {feats_name:14s} MAE {s['margin_mae_pp']:.2f}  "
          f"P@50 {s['precision_at_50']:.2f}  cov {s['coverage_80']:.2f}")


# Baselines
b1 = evaluate.run(models.Persistence(), train, val)
b2 = evaluate.run(models.UniformMidtermSwing(), train, val)
record("B", None, "-", b1)
record("B", None, "-", b2)

# E1 regularized linear
lin = {}
for mk in (models.ridge, models.lasso):
    r = evaluate.run(mk(FEATURES), train, val)
    lin[r["summary"]["model"]] = r
    record("E1", None, "all", r)
best_lin_name = min(lin, key=lambda k: lin[k]["summary"]["margin_mae_pp"])
best_lin = lin[best_lin_name]

# E2 nonlinear
nonlin = {}
for mk in (models.GAM, models.lgbm):
    r = evaluate.run(mk(FEATURES), train, val)
    nonlin[r["summary"]["model"]] = r
    record("E2", None, "all", r)
best_nl_name = min(nonlin, key=lambda k: nonlin[k]["summary"]["margin_mae_pp"])
lin_mae = best_lin["summary"]["margin_mae_pp"]
nl_mae = nonlin[best_nl_name]["summary"]["margin_mae_pp"]
nl_gain = 1 - nl_mae / lin_mae
if nl_gain >= C.NONLINEAR_MIN_GAIN:
    selected, reason = best_nl_name, f"{best_nl_name} beats {best_lin_name} by {nl_gain:.1%} (>= 5% rule)"
else:
    selected, reason = best_lin_name, (f"{best_nl_name} is only {nl_gain:.1%} better than {best_lin_name} "
                                       f"(< 5% rule), so the simpler linear model is kept")
print("SELECTION:", reason)

makers = {"Ridge": models.ridge, "Lasso": models.lasso, "GAM": models.GAM, "LightGBM": models.lgbm}
sel_mae = min(lin_mae, nl_mae) if selected == best_nl_name else lin_mae

# E3 ablation of the selected model
groups = {
    "no_acs": [f for f in FEATURES if f not in C.ACS_FEATURES],
    "no_history": [f for f in FEATURES if f not in ("sen_dev_rel", "has_sen_dev", "pres_trend")],
    "pres_only": ["pres_prev", "state_pres_prev", "log_pres_votes"],
}
ablation = {}
for name, feats in groups.items():
    r = evaluate.run(makers[selected](feats), train, val)
    record("E3", None, name, r)
    ablation[name] = r["summary"]["margin_mae_pp"]
dropped = [g for g, mae in ablation.items() if g != "pres_only" and mae <= sel_mae]
final_feats = FEATURES
if "no_acs" in dropped:
    final_feats = groups["no_acs"]
elif "no_history" in dropped:
    final_feats = groups["no_history"]

tab = pd.DataFrame(rows)
cols = ["experiment", "model", "features", "margin_mae_pp", "bias_margin_pp", "precision_at_50",
        "watchlist_hits", "events_total", "flip_recall", "flips_total", "coverage_80",
        "interval_halfwidth_margin_pp", "cv_mae_swing_pp", "params"]
tab[cols].to_csv(C.TABLES / "experiments_backtest_2022.csv", index=False)

b2_mae = b2["summary"]["margin_mae_pp"]
decision = {
    "selected_model": selected,
    "selected_features": final_feats,
    "selection_reason": reason,
    "feature_groups_dropped": dropped,
    "backtest_2022": {
        "B1_mae": b1["summary"]["margin_mae_pp"], "B2_mae": b2_mae,
        "best_linear": best_lin_name, "best_linear_mae": lin_mae,
        "best_nonlinear": best_nl_name, "best_nonlinear_mae": nl_mae,
        "selected_rel_gain_vs_B2": 1 - sel_mae / b2_mae,
        "ablation_mae": ablation,
    },
    "train_years_final": C.TRAIN_YEARS_FINAL,
    "frozen_before_2026": True,
}
(C.MODELS / "selected_model.json").write_text(json.dumps(decision, indent=2, default=str))
print(json.dumps(decision, indent=2, default=str))
