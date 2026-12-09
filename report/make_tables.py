"""Write every number and table the LaTeX report uses, straight from outputs/ (run after run_all.py).

    python report/make_tables.py      # writes report/generated/*.tex
    cd report && latexmk -pdf main.tex
"""
import json
import re
import subprocess
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1]
T, OUT = R / "outputs" / "tables", R / "report" / "generated"
OUT.mkdir(parents=True, exist_ok=True)
J = lambda f: json.loads((T / f).read_text())  # noqa: E731

res, post, robs, ext = J("test_2026_results.json"), J("posthoc_2026.json"), J("robustness_summary.json"), J("test_2026_extra.json")
aud, audit, grid, stab = J("audit_corrected_rerun.json"), J("audit_summary.json"), J("grid_sensitivity_2022.json"), J("selection_stability.json")
v2t = J("v2_test_2026_results.json")
sel = json.loads((R / "outputs/models/selected_model.json").read_text())
v2s = json.loads((R / "outputs/models/v2_selected.json").read_text())
S = {r["system"]: r for r in res["summary"]}
b2, b1, dec = res["bootstrap_vs_B2"], res["bootstrap_vs_B1"], res["decomposition_selected"]
p3 = post["P3_statewide_estimate_with_poll_error_2026"]
yrs = pd.read_csv(T / "diagnostic_mean_swing_by_year.csv", index_col=0).mean_signed_swing_margin_pts
sbias = pd.read_csv(T / "test_2026_state_bias_by_system.csv", index_col=0)
fimp = pd.read_csv(T / "selected_feature_importance.csv")
seedp = pd.read_csv(T / "robustness_seed_precision.csv")
lomo, bsel = stab["leave_one_midterm_out"], stab["bootstrap_2022_lightgbm_vs_ridge"]
anch = {(r["system"], r["states"][:3]): r for r in v2t["anchored_real_polls_2026"]}
A = anch[("B2 anchored to polls (= B1 anchored)", "all")]
A11 = anch[("B2 anchored to polls (= B1 anchored)", "11 ")]
AX = anch[("B2 anchored to polls (= B1 anchored)", "exa")]
cand26 = {r["system"]: r for r in v2t["exploratory_candidates_2026"]}
lomo_tab = pd.read_csv(T / "v2_selection_lomo.csv").set_index("candidate")
commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=R, capture_output=True, text=True).stdout.strip() or "unknown"

f1, f2 = (lambda x: f"{x:.1f}"), (lambda x: f"{x:.2f}")
pc = lambda x: (f"{x:+.0%}" if abs(x) >= 0.005 else f"{x:+.1%}").replace("%", r"\%").replace("-", "−")  # noqa: E731
pc1 = lambda x: f"{x:+.1%}".replace("%", r"\%").replace("-", "−")  # noqa: E731
sg = lambda x, d=1: f"{x:+.{d}f}".replace("-", "−")  # noqa: E731

M = {  # \newcommand names: letters only
    "Commit": commit, "CommitShort": commit[:12],
    "NTest": f"{res['n_test_counties']:,}", "NStates": str(res["n_test_states"]),
    "SelBtMAE": f2(sel["backtest_2022"]["ablation_mae"]["no_history"]), "BtwoBtMAE": f2(sel["backtest_2022"]["B2_mae"]),
    "SelMAE": f2(S["Selected"]["margin_mae_pp"]), "BtwoMAE": f2(S["B2"]["margin_mae_pp"]), "BoneMAE": f2(S["B1"]["margin_mae_pp"]),
    "RidgeMAE": f2(S["Ridge (all features)"]["margin_mae_pp"]),
    "SelPfifty": f2(S["Selected"]["precision_at_50"]), "BtwoPfifty": f2(S["B2"]["precision_at_50"]),
    "GainBtwo": pc1(b2["rel_gain"]), "GainBtwoLo": pc(b2["rel_gain_ci"][0]), "GainBtwoHi": pc(b2["rel_gain_ci"][1]),
    "GainBone": pc(b1["rel_gain"]), "GainBoneLo": pc(b1["rel_gain_ci"][0]), "GainBoneHi": pc(b1["rel_gain_ci"][1]),
    "MaeDiff": sg(b2["mae_diff_pp"], 2), "MaeDiffLo": sg(b2["mae_diff_ci"][0], 2), "MaeDiffHi": sg(b2["mae_diff_ci"][1], 2),
    "StateShare": f"{dec['mse_share_state']:.0%}".replace("%", r"\%"),
    "WaveSwing": sg(res["actual_mean_swing_pp_margin"]), "SwingFourteen": sg(yrs.loc[2014]),
    "SwingEighteen": sg(yrs.loc[2018]), "SwingTwentytwo": sg(yrs.loc[2022]),
    "SelCov": f2(S["Selected"]["coverage_80"]), "EventsTotal": str(S["Selected"]["events_total"]),
    "BaseRate": f"{ext['event_base_rate']:.1%}".replace("%", r"\%"), "BaseRateNum": f2(ext["event_base_rate"]),
    "FlipsRD": str(ext["flips_R_to_D"]),
    "SelStillCounting": str(ext["selected_watchlist_counties_still_counting"]),
    "BtwoStillCounting": str(ext["B2_watchlist_counties_still_counting"]),
    "SelPLo": f2(ext["precision_at_50_wilson95_by_system"]["Selected"][0]), "SelPHi": f2(ext["precision_at_50_wilson95_by_system"]["Selected"][1]),
    "BtwoPLo": f2(ext["precision_at_50_wilson95_by_system"]["B2"][0]), "BtwoPHi": f2(ext["precision_at_50_wilson95_by_system"]["B2"][1]),
    "TopSplit": f"{fimp.iloc[0].split_share:.0%}".replace("%", r"\%"),
    "SdSel": f1(sbias.loc["SD across states", "Selected"]), "SdBtwo": f1(sbias.loc["SD across states", "B2"]),
    "MedSpearman": f2(robs["median_within_state_spearman"]),
    "PtwoSel": f1(post["P2_statewide_known_2026"]["mae_selected_plus_state"]),
    "PtwoBtwo": f1(post["P2_statewide_known_2026"]["mae_B2_plus_state"]),
    "PoneRank": f2(post["test_2026"]["mae_P1_income_rank"]), "PoneNominal": f2(post["test_2026"]["mae_selected_nominal_income"]),
    "PthreeBtwoMAE": f1(p3["B2"]["poll_sd_4"]["mae_mean"]), "PthreeBtwoP": f2(p3["B2"]["poll_sd_4"]["precision_at_50_mean"]),
    "PthreeSelMAE": f1(p3["selected"]["poll_sd_4"]["mae_mean"]), "PthreeSelP": f2(p3["selected"]["poll_sd_4"]["precision_at_50_mean"]),
    "SeedLo": f2(robs["seed_mae_range"][0]), "SeedHi": f2(robs["seed_mae_range"][1]),
    "SeedPLo": f2(seedp.precision_at_50.min()), "SeedPHi": f2(seedp.precision_at_50.max()),
    "AudSelMAE": f2(aud["test_2026"]["selected_mae"]), "AudBtwoMAE": f2(aud["test_2026"]["B2_mae"]),
    "AudGain": pc1(aud["test_2026"]["bootstrap_vs_B2"]["rel_gain"]),
    "AudSelP": f2(aud["test_2026"]["selected_precision_at_50"]), "AudBtwoP": f2(aud["test_2026"]["B2_precision_at_50"]),
    "MedslDiff": str(audit["medsl_crosscheck_mean_abs_diff_pp"]),
    "MedslExact": f"{audit['medsl_crosscheck_share_exact']:.0%}".replace("%", r"\%"),
    "GridLgbm": f2(grid["extended_grid_results_2022"]["LightGBM"]["mae_2022"]),
    "GridGain": f"{grid['nonlinear_gain_vs_linear']:.0%}".replace("%", r"\%"),
    "LomoFourteenGain": pc1(lomo["2014"]["lightgbm_gain_vs_ridge"]),
    "LomoEighteenBtwo": f1(lomo["2018"]["mae"]["B2"]), "LomoEighteenLgbm": f1(lomo["2018"]["mae"]["LightGBM"]),
    "BselLo": pc(bsel["rel_gain_ci"][0]), "BselHi": pc(bsel["rel_gain_ci"][1]),
    # version 2
    "VtwoBest": "SVR", "VtwoBestMAE": f2(v2s["best_mae_mean"]), "VtwoBtwoMAE": f2(v2s["B2_mae_mean"]),
    "VtwoGain": pc1(v2s["gain_vs_B2"]), "VtwoWins": str(v2s["years_beating_B2"]),
    "VtwoRidgeTest": f2(cand26["V2-R"]["margin_mae_pp"]),
    # real-poll anchored test
    "AnchMAE": f2(A["margin_mae_pp"]), "AnchGain": pc(A["rel_gain_vs_B2"]),
    "AnchGainLo": pc(A["rel_gain_ci"][0]), "AnchGainHi": pc(A["rel_gain_ci"][1]),
    "AnchDiffLo": f2(A["mae_diff_ci"][0]), "AnchDiffHi": f2(A["mae_diff_ci"][1]),
    "AnchP": f2(A["precision_at_50"]), "AnchCov": f2(A["coverage_80_within_state_interval"]),
    "AnchHalf": f1(A["interval_halfwidth_margin_pp"]),
    "AnchElevenMAE": f2(A11["margin_mae_pp"]), "AnchElevenBtwo": f2(A11["B2_unanchored_mae_pp"]),
    "AnchElevenGain": pc(A11["rel_gain_vs_B2"]), "AnchElevenP": f2(A11["precision_at_50"]),
    "AnchElevenBtwoP": f2(A11["B2_unanchored_precision_at_50"]),
    "AnchExactMAE": f2(AX["margin_mae_pp"]), "AnchExactP": f2(AX["precision_at_50"]),
    "RidgeHalf": f1(S["Ridge (all features)"]["interval_halfwidth_margin_pp"]),
    "PollBias": f1(v2t["mean_poll_error_pts"]).replace("-", "−"), "PollMAE": f1(v2t["mean_abs_poll_error_pts"]),
}
fp = v2s["fold_params"]
ks = [fp["V2-K"][y] for y in ("2014", "2018", "2022")]
M.update({
    "KmK": str(ks[0]["k"]) if len({k["k"] for k in ks}) == 1 else "/".join(str(k["k"]) for k in ks),
    "KmSilLo": f2(min(k["silhouette"] for k in ks)), "KmSilHi": f2(max(k["silhouette"] for k in ks)),
    "KmAriLo": f2(min(k["stability_ari"] for k in ks)), "KmAriHi": f2(max(k["stability_ari"] for k in ks)),
    "SvrC": "/".join(sorted({str(fp["V2-S"][y]["C_"]) for y in ("2014", "2018", "2022")})),
    "MlpAlpha": "/".join(sorted({str(fp["V2-N"][y]["alpha"]) for y in ("2014", "2018", "2022")})),
    "RidgeAlpha": " to ".join(f"{a:,.0f}" for a in sorted({fp["V2-R"][y]["alpha"] for y in ("2014", "2018", "2022")})[::max(1, len({fp["V2-R"][y]["alpha"] for y in ("2014", "2018", "2022")}) - 1)]),
})
# prose writes "percent": macros carry the number only, plus an unsigned copy
for k in list(M):
    if "\\%" in M[k]:
        M[k] = M[k].replace("\\%", "")
        M[k + "Abs"] = M[k].lstrip("+−")
with open(OUT / "numbers.tex", "w") as fh:
    fh.write("% generated by report/make_tables.py from outputs/ -- do not edit\n")
    for k, v in M.items():
        fh.write(f"\\newcommand{{\\n{k}}}{{{v}}}\n")


def table(name, header, rows, spec, hl=()):
    spec = spec.replace("X", "Y").replace("p{", "P{")
    lines = [f"\\begin{{tabularx}}{{\\linewidth}}{{{spec}}}", "\\toprule", " & ".join(f"\\textbf{{{h}}}" for h in header) + r" \\", "\\midrule"]
    for i, r in enumerate(rows):
        pre = r"\rowcolor{hl} " if i in hl else ""
        lines.append(pre + " & ".join(str(c) for c in r) + r" \\")
    lines += ["\\bottomrule", "\\end{tabularx}"]
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")


# ---- v1 backtest experiments
bt = pd.read_csv(T / "experiments_backtest_2022.csv")
ids = ["B1", "B2", "E1a", "E1b", "E2a", "E2b", "E3a", "E3b", "E3c"]
names = ["B1 persistence: last presidential share", "B2 uniform midterm swing vs president's party",
         "Ridge, all features + sign interactions", "Lasso, all features", "GAM (splines), all features",
         "LightGBM, all features", "LightGBM without ACS", "LightGBM without electoral history", "LightGBM, presidential results only"]
outc = ["baseline", "baseline to beat", "best linear", "not kept", "not kept", r"best nonlinear (+8.9\% vs Ridge)",
        "ACS kept (worse without)", "selected: history dropped", "reference"]
table("tab_backtest", ["ID", "System", "2022 MAE", "Bias", "P@50", "Outcome"],
      [[ids[i], names[i], f2(r.margin_mae_pp), sg(r.bias_margin_pp), f2(r.precision_at_50), outc[i]] for i, r in bt.iterrows()],
      "l X r r r l", hl=(7,))

# ---- v1 2026 results
rows = []
for k, nm in [("B1", "B1 persistence"), ("B2", "B2 uniform midterm swing"), ("Ridge (all features)", "Ridge, all features"),
              ("Selected", "LightGBM (selected on 2022)")]:
    r = S[k]
    rows.append([nm, f2(r["margin_mae_pp"]), sg(r["bias_margin_pp"]), f"{r['precision_at_50']:.2f} ({r['watchlist_hits']}/50)",
                 f2(r["flip_recall"]), f2(r["coverage_80"]), f"{r['state_shock_share_of_mse']:.0%}".replace("%", r"\%")])
table("tab_test2026", ["System (refit on 2014 to 2022)", "MAE", "Bias", "P@50 (hits)", "Flip recall", "80\\% cov.", "State share of MSE"],
      rows, "X r r r r r r", hl=(1,))

# ---- states
sl = pd.read_csv(T / "test_2026_slices.csv")
st = sl[sl.slice == "state_po"].sort_values("mae_selected", ascending=False)
table("tab_states", ["State", "n", "Model MAE", "Model bias", "B2 MAE", "Better"],
      [[r.group, int(r.n), f1(r.mae_selected), sg(r.bias_selected), f1(r.mae_B2), "model" if r.mae_selected < r.mae_B2 else "B2"]
       for _, r in st.iterrows()], "l r r r r X")
oth = sl[sl.slice != "state_po"]
table("tab_slices", ["Slice", "Group", "n", "Model MAE", "Bias", "B2 MAE"],
      [[r.slice.replace("_", " "), str(r.group).replace("%", r"\%").replace("_", " "), int(r.n), f1(r.mae_selected),
        sg(r.bias_selected), f1(r.mae_B2)] for _, r in oth.iterrows()], "l X r r r r")

# ---- robustness
rob = pd.read_csv(T / "robustness_2026.csv")
lo = rob[rob.test == "leave one state out"]
LAB = {"all 12 states, train 2014-2022": "all 12 states, train 2014 to 2022", "train 2018-2022": "train 2018 to 2022", "vote-weighted MAE": "error weighted by votes",
       "train 2010-2022 (2010 uses ACS 2009: leak flag)": "train 2010 to 2022 (2010 uses ACS 2009)",
       "exclude counties < 2,000 presidential votes": "exclude counties under 2,000 votes"}
rr = []
seeds = rob[rob.test == "random seed"]
for _, r in rob[~rob.test.isin(["leave one state out", "random seed"])].iterrows():
    rr.append([r.test, LAB.get(r.variant, r.variant), int(r.n), f2(r.mae_selected), f2(r.mae_B2), pc(r.rel_gain_vs_B2)])
rr.append(["random seed", "five LightGBM seeds", int(seeds.n.iloc[0]), f"{seeds.mae_selected.min():.2f} to {seeds.mae_selected.max():.2f}",
           f2(seeds.mae_B2.iloc[0]), f"{pc(seeds.rel_gain_vs_B2.min())} to {pc(seeds.rel_gain_vs_B2.max())}"])
rr.insert(1, ["leave one state out", "12 runs, only removing TX gives a positive gain",
              f"{lo.n.min()} to {lo.n.max()}", f"{lo.mae_selected.min():.2f} to {lo.mae_selected.max():.2f}",
              f"{lo.mae_B2.min():.2f} to {lo.mae_B2.max():.2f}", f"{pc(lo.rel_gain_vs_B2.min())} to {pc(lo.rel_gain_vs_B2.max())}"])
rr.append(["corrected training data", "runoffs and races without both parties fixed, selection repeated",
           str(aud["rows_by_year"]["2026"]), f2(aud["test_2026"]["selected_mae"]), f2(aud["test_2026"]["B2_mae"]),
           pc(aud["test_2026"]["bootstrap_vs_B2"]["rel_gain"])])
table("tab_robust", ["Test", "Variant", "n", "Model MAE", "B2 MAE", "Gain vs B2"],
      [[re.sub(r"(?<!\\)%", r"\\%", c) if isinstance(c, str) else c for c in r] for r in rr], "p{3.2cm} X r r r r")

# ---- v2 selection
NM = {"B2": ("B2 swing rule (baseline)",), "V2-R": ("Ridge on the deviation from B2",),
      "V2-K": ("$k$-means county types",), "V2-S": ("SVR, RBF kernel",),
      "V2-G": ("LightGBM, aligned features",), "V2-N": ("Neural network (MLP, early stopping)",)}
b2m = lomo_tab.loc["B2", "mae_mean"]
rows = []
for c in ["B2", "V2-S", "V2-N", "V2-R", "V2-K", "V2-G"]:
    r = lomo_tab.loc[c]
    wins = sum(r[f"mae_{y}"] < lomo_tab.loc["B2", f"mae_{y}"] for y in (2014, 2018, 2022))
    rows.append([NM[c][0], f2(r.mae_2014), f2(r.mae_2018), f2(r.mae_2022), f2(r.mae_mean),
                 "--" if c == "B2" else pc1(1 - r.mae_mean / b2m), "--" if c == "B2" else f"{wins} of 3", f2(r.p50_mean)])
table("tab_v2_lomo", ["Candidate", "2014", "2018", "2022", "Mean", "vs B2", "Years better", "P@50"], rows,
      "X r r r r r r r", hl=(1,))

rows = []
for c in ["B2", "V2-S", "V2-N", "V2-R", "V2-K", "V2-G"]:
    r = cand26[c]
    rows.append([NM[c][0], f2(r["margin_mae_pp"]), sg(r["bias_margin_pp"]), f2(r["precision_at_50"]), f2(r["coverage_80"])])
table("tab_v2_2026", ["Candidate, refit on 2014 to 2022", "2026 MAE", "Bias", "P@50", "80\\% cov."], rows, "X r r r r")

# ---- real-poll anchored test
order = [("B2 anchored to polls (= B1 anchored)", "B2 = B1 (recommended)"), ("V2-K anchored to polls", "$k$-means county types (not selected)"),
         ("V2-G anchored to polls", "LightGBM, aligned features (not selected)"), ("V2-R anchored to polls", "Ridge (not selected)"),
         ("V2-S anchored to polls", "SVR (best candidate of the extension)"), ("V2-N anchored to polls", "Neural network (not selected)"),
         ("v1 LightGBM anchored to polls", "Main model, LightGBM (frozen)")]
rows = []
for key, lab in order:
    r = anch[(key, "all")]
    rows.append([lab, f2(r["margin_mae_pp"]), f"{pc(r['rel_gain_vs_B2'])} ({pc(r['rel_gain_ci'][0])} to {pc(r['rel_gain_ci'][1])})",
                 f2(r["precision_at_50"]), f2(r["coverage_80_within_state_interval"]), "yes" if r["passes_v1_rules"] else "no"])
table("tab_anchor", ["Anchored to final poll averages", "MAE", "Gain vs B2 (95\\% CI)", "P@50", "80\\% cov.", "Passes"],
      rows, "X r l r r l", hl=(0,))

pe = pd.read_csv(T / "v2_poll_error_by_state.csv")
table("tab_pollerr", ["State"] + list(pe.state), [["Final poll average"] + [sg(x) for x in pe.poll_dem_margin],
                                                    ["Actual result"] + [sg(x) for x in pe.actual_dem_margin],
                                                    ["Poll error"] + [sg(x) for x in pe.poll_error_pts]],
      "X" + " r" * len(pe))
print(f"wrote {len(M)} numbers and 10 tables to {OUT} (commit {commit[:12]})")
