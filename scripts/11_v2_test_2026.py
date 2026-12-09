"""Step 11: version 2 on the 2026 test (docs/PREREGISTRATION_v2.md), run after the v2
selection was committed (e985473).

(a) The selected v2 system (B2, because no candidate passed the selection rule) under the v1 contract.
(b) Exploratory: every v2 candidate scored once on 2026. Not used for any decision.
(c) The recommended configuration on REAL data: each system anchored to the final pre-election
    polling average of each state (data/raw/polls), scored with the v1 contract against unanchored B2.

    python scripts/11_v2_test_2026.py
"""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from redorblue import config as C, features, metrics as M, v2  # noqa: E402

sel = json.loads((C.MODELS / "v2_selected.json").read_text())
panel, _ = features.build_panel(include_2026=True)
panel = v2.add_v2_features(panel[panel.year.isin([2014, 2018, 2022, 2026])].reset_index(drop=True))
train = panel[panel.year.isin(C.TRAIN_YEARS_FINAL)].reset_index(drop=True)
test = panel[panel.year == 2026].reset_index(drop=True)
tau = float(np.quantile(np.abs(train.swing), C.LARGE_SWING_QUANTILE))
ev = M.event(test)


def loyo(model, within=False):
    res = []
    for y in C.TRAIN_YEARS_FINAL:
        tr, va = train[train.year != y], train[train.year == y].reset_index(drop=True)
        m = copy.deepcopy(model).fit(tr)
        r = pd.Series(va.share.to_numpy() - v2.predict_share(m, va))
        if within:
            r = r - r.groupby(va.state_po.to_numpy()).transform("mean")
        res.append(r.to_numpy())
    return np.concatenate(res)


def summarize(name, yhat, resid):
    q = float(np.quantile(np.abs(resid), C.INTERVAL_LEVEL))
    pe = M.event_probability(test, yhat, resid, tau)
    p50, top = M.precision_at_k(pe, ev)
    return {"system": name, "margin_mae_pp": M.margin_mae(test.share, yhat),
            "bias_margin_pp": float(200 * np.mean(yhat - test.share)), "precision_at_50": p50,
            "watchlist_hits": int(ev[top].sum()), "coverage_80": M.coverage(test.share, yhat, q),
            "interval_halfwidth_margin_pp": 200 * q}


# ---------------- (a) + (b): unanchored
fitted, preds, rows = {}, {}, []
for cid, fac in v2.CANDIDATES.items():
    mdl = fac(sel["selected_features"] if cid != "B2" else None)
    m = copy.deepcopy(mdl).fit(train)
    fitted[cid], preds[cid] = (mdl, m), v2.predict_share(m, test)
    rows.append(summarize(cid, preds[cid], loyo(mdl)))
    print(rows[-1]["system"], round(rows[-1]["margin_mae_pp"], 2), rows[-1]["precision_at_50"], flush=True)
unanch = pd.DataFrame(rows)
v1 = pd.read_csv(C.PREDICTIONS / "forecast_2026_senate_counties.csv", dtype={"county_fips": str})
v1 = v1.set_index("county_fips").loc[test.county_fips]
preds["v1 LightGBM (frozen)"] = v1.forecast_dem_share.to_numpy()
preds["B1"] = test.pres_prev.to_numpy()
b2_hat = preds["B2"]

# ---------------- (c): anchored to real final polling averages
polls = pd.read_csv(C.RAW / "polls" / "pollcheck_final_2026_senate.csv")
poll_share = {r.state_po: 0.5 + r.dem_margin_pts / 200 for r in polls.itertuples()}
real_polls = {s: v for s, v in poll_share.items() if not polls.set_index("state_po").loc[s, "is_estimate"]}
# benchmark: the exact 2026 statewide result (vote-weighted), which no desk could know in advance
w = (test.dem_votes + test.rep_votes).to_numpy()
actual_state = {s: float(np.average(g.share, weights=w[g.index])) for s, g in test.groupby("state_po")}
anch_rows, anch_preds = [], {}
systems = [("B2 anchored to polls (= B1 anchored)", b2_hat, fitted["B2"][0])]
systems += [(f"{c} anchored to polls", preds[c], fitted[c][0]) for c in v2.CANDIDATES if c != "B2"]
systems += [("v1 LightGBM anchored to polls", preds["v1 LightGBM (frozen)"], None)]
for name, base, model_for_resid in systems:
    for label, est in [("all 12 states (VA = estimate)", poll_share), ("11 states with a real poll average", real_polls),
                       ("exact 2026 statewide result (benchmark)", actual_state)]:
        k = test.state_po.isin(est.keys()).to_numpy()
        ya = M.anchor_to_states(test, base, est)
        # within-state LOYO residuals of the base system (v1 has no v2 refit, so B2's are used)
        resid = loyo(model_for_resid if model_for_resid is not None else fitted["B2"][0], within=True)
        sub = test[k].reset_index(drop=True)
        q = float(np.quantile(np.abs(resid), C.INTERVAL_LEVEL))
        ev_k = M.event(sub)
        pe = M.event_probability(sub, ya[k], resid, tau)
        p50, top = M.precision_at_k(pe, ev_k)
        boot = M.cluster_bootstrap_gain(sub, ya[k], b2_hat[k])
        p50_b2 = M.precision_at_k(M.event_probability(sub, b2_hat[k], loyo(fitted["B2"][0]), tau), ev_k)[0]
        anch_rows.append({"system": name, "states": label, "n": int(k.sum()),
                          "margin_mae_pp": M.margin_mae(sub.share, ya[k]),
                          "B2_unanchored_mae_pp": M.margin_mae(sub.share, b2_hat[k]),
                          "rel_gain_vs_B2": boot["rel_gain"], "rel_gain_ci": boot["rel_gain_ci"],
                          "mae_diff_ci": boot["mae_diff_ci"], "precision_at_50": p50,
                          "B2_unanchored_precision_at_50": p50_b2,
                          "coverage_80_within_state_interval": M.coverage(sub.share, ya[k], q),
                          "interval_halfwidth_margin_pp": 200 * q,
                          "passes_v1_rules": bool(boot["rel_gain"] >= C.MIN_REL_MAE_GAIN and p50 > p50_b2
                                                  and boot["mae_diff_ci"][0] > 0)})
        anch_preds[(name, label)] = ya
anch = pd.DataFrame(anch_rows)

# poll error by state (statewide two-party D share, vote-weighted actual)
poll_err = pd.DataFrame({"state": list(poll_share), "poll_dem_margin": [200 * poll_share[s] - 100 for s in poll_share],
                         "actual_dem_margin": [200 * actual_state[s] - 100 for s in poll_share]})
poll_err["poll_error_pts"] = poll_err.poll_dem_margin - poll_err.actual_dem_margin
poll_err.round(2).to_csv(C.TABLES / "v2_poll_error_by_state.csv", index=False)

unanch.round(4).to_csv(C.TABLES / "v2_test_2026_candidates.csv", index=False)
anch.round(4).to_csv(C.TABLES / "v2_test_2026_anchored_real_polls.csv", index=False)
out = {
    "selected_v2": sel["selected"],
    "v2_verdict": ("v2 = B2: nothing to compare; the model-based approach is not adopted"
                   if sel["selected"] == "B2" else "see candidates table"),
    "exploratory_candidates_2026": unanch.to_dict(orient="records"),
    "anchored_real_polls_2026": anch.to_dict(orient="records"),
    "mean_poll_error_pts": float(poll_err.poll_error_pts.mean()),
    "mean_abs_poll_error_pts": float(poll_err.poll_error_pts.abs().mean()),
}
(C.TABLES / "v2_test_2026_results.json").write_text(json.dumps(out, indent=2, default=float))
print(unanch.round(3).to_string(index=False))
print(anch.drop(columns=["rel_gain_ci", "mae_diff_ci"]).round(3).to_string(index=False))
print(poll_err.round(1).to_string(index=False))
