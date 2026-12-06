"""Step 10: version 2 selection by leave-one-midterm-out (docs/PREREGISTRATION_v2.md).
2026 is never loaded here.

    python scripts/10_v2_selection.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from redorblue import config as C, metrics as M, v2  # noqa: E402

panel = pd.read_csv(C.PROCESSED / "panel_2010_2022.csv", dtype={"county_fips": str})
panel = v2.add_v2_features(panel[panel.year.isin([2014, 2018, 2022])].reset_index(drop=True))
YEARS = [2014, 2018, 2022]


def score(model_factory, feats):
    out = {}
    for v in YEARS:
        tr = panel[panel.year != v].reset_index(drop=True)
        va = panel[panel.year == v].reset_index(drop=True)
        m = v2.fit_copy(model_factory(feats), tr)
        yhat = v2.predict_share(m, va)
        # event probability for the watchlist: in-sample training residuals (selection only)
        resid = tr.share.to_numpy() - v2.predict_share(m, tr)
        tau = float(np.quantile(np.abs(tr.swing), C.LARGE_SWING_QUANTILE))
        p50 = M.precision_at_k(M.event_probability(va, yhat, resid, tau), M.event(va))[0]
        out[v] = {"mae": M.margin_mae(va.share, yhat), "p50": p50, "params": getattr(m, "params_", {})}
    return out


rows, folds = [], {}
for cid, fac in v2.CANDIDATES.items():
    r = score(fac, v2.ALL_FEATURES)
    folds[cid] = r
    rows.append({"candidate": cid, **{f"mae_{y}": r[y]["mae"] for y in YEARS},
                 "mae_mean": np.mean([r[y]["mae"] for y in YEARS]),
                 **{f"p50_{y}": r[y]["p50"] for y in YEARS},
                 "p50_mean": np.mean([r[y]["p50"] for y in YEARS])})
    print(cid, {y: round(r[y]["mae"], 2) for y in YEARS}, round(rows[-1]["mae_mean"], 2), flush=True)
tab = pd.DataFrame(rows)

b2 = tab.set_index("candidate").loc["B2"]
cands = tab[tab.candidate != "B2"].sort_values("mae_mean")
best = cands.iloc[0]
gain = 1 - best.mae_mean / b2.mae_mean
wins = int(sum(best[f"mae_{y}"] < b2[f"mae_{y}"] for y in YEARS))
selected = best.candidate if (gain >= 0.05 and wins >= 2) else "B2"

ablation, feats = {}, v2.ALL_FEATURES
if selected != "B2":
    for g, drop in {"no_seat": v2.SEAT_FEATURES, "no_acs": C.ACS_FEATURES}.items():
        f = [x for x in v2.ALL_FEATURES if x not in drop]
        r = score(v2.CANDIDATES[selected], f)
        ablation[g] = float(np.mean([r[y]["mae"] for y in YEARS]))
    for g, drop in {"no_seat": v2.SEAT_FEATURES, "no_acs": C.ACS_FEATURES}.items():
        if ablation[g] <= best.mae_mean:
            feats = [x for x in feats if x not in drop]

tab.round(4).to_csv(C.TABLES / "v2_selection_lomo.csv", index=False)
decision = {
    "rule": "lowest mean leave-one-midterm-out MAE; must beat B2 by >= 5% and in >= 2 of 3 years, else B2",
    "best_candidate": best.candidate, "best_mae_mean": float(best.mae_mean), "B2_mae_mean": float(b2.mae_mean),
    "gain_vs_B2": float(gain), "years_beating_B2": wins,
    "selected": selected, "selected_features": feats, "ablation_mae_mean": ablation,
    "fold_params": {c: {str(y): folds[c][y]["params"] for y in YEARS} for c in folds},
    "2026_loaded": False,
}
(C.MODELS / "v2_selected.json").write_text(json.dumps(decision, indent=2, default=str))
print(tab.round(3).to_string(index=False))
print(json.dumps({k: decision[k] for k in ("best_candidate", "gain_vs_B2", "years_beating_B2", "selected",
                                          "selected_features", "ablation_mae_mean")}, indent=2, default=str))
