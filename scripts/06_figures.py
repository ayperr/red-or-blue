"""Step 6: figures for the report and presentation (PNG, 200 dpi).

    python scripts/06_figures.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from redorblue import config as C  # noqa: E402

C.FIGURES.mkdir(parents=True, exist_ok=True)
# Reference palette, categorical slots in fixed order (validated adjacent pairs)
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SYS_COLOR = {"B1 persistence": AQUA, "B2 uniform midterm swing": ORANGE,
             "Ridge": YELLOW, "LightGBM (selected)": BLUE}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 200,
})


def title(ax, t, sub=None):
    ax.set_title(t, loc="left", fontsize=12, fontweight="bold", color=INK, pad=18 if sub else 8)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9, color=INK2)


bt = pd.read_csv(C.TABLES / "experiments_backtest_2022.csv")
t26 = pd.read_csv(C.TABLES / "test_2026_summary.csv")
res = json.loads((C.TABLES / "test_2026_results.json").read_text())
rob = pd.read_csv(C.TABLES / "robustness_2026.csv")
post = json.loads((C.TABLES / "posthoc_2026.json").read_text())
pred = pd.read_csv(C.PREDICTIONS / "forecast_2026_senate_counties.csv", dtype={"county_fips": str})

# ---------------------------------------------------------------- F1 headline
bt_all = bt[bt.features.isin(["-", "all"])]
mae22 = {"B1 persistence": bt_all[bt_all.model == "B1 persistence"].margin_mae_pp.iloc[0],
         "B2 uniform midterm swing": bt_all[bt_all.model == "B2 uniform midterm swing"].margin_mae_pp.iloc[0],
         "Ridge": bt_all[bt_all.model == "Ridge"].margin_mae_pp.iloc[0],
         "LightGBM (selected)": bt[(bt.experiment == "E3") & (bt.features == "no_history")].margin_mae_pp.iloc[0]}
mae26 = {"B1 persistence": t26[t26.system == "B1"].margin_mae_pp.iloc[0],
         "B2 uniform midterm swing": t26[t26.system == "B2"].margin_mae_pp.iloc[0],
         "Ridge": t26[t26.system == "Ridge (all features)"].margin_mae_pp.iloc[0],
         "LightGBM (selected)": t26[t26.system == "Selected"].margin_mae_pp.iloc[0]}
fig, ax = plt.subplots(figsize=(8, 4.2))
groups = ["2022 backtest\n(model selection)", "2026 sealed test\n(the real decision)"]
w = 0.19
for i, (name, col) in enumerate(SYS_COLOR.items()):
    vals = [mae22[name], mae26[name]]
    xs = np.arange(2) + (i - 1.5) * (w + 0.015)
    ax.bar(xs, vals, width=w, color=col, label=name, edgecolor="white", linewidth=1)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.25, f"{v:.1f}", ha="center", fontsize=8.5, color=INK)
ax.set_xticks(range(2), groups)
ax.set_ylabel("Mean absolute error, county margin (pts)")
ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.18), fontsize=8.5)
title(ax, "The model won the 2022 backtest but lost to the simple swing rule in 2026",
      "Lower is better. 2022: 2,021 counties, 31 states. 2026: 1,236 counties, 12 states.")
fig.tight_layout()
fig.savefig(C.FIGURES / "f1_headline_mae.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- F2 state shock
sb_sel = res["decomposition_selected"]["state_bias_by_state_pp"]
p = pred.assign(e_b2=200 * (pred.b2_forecast - pred.actual_dem_share))
sb_b2 = p.groupby("state").e_b2.mean().to_dict()
states = sorted(sb_sel, key=lambda s: sb_sel[s])
fig, ax = plt.subplots(figsize=(8, 4.4))
y = np.arange(len(states))
for i, s in enumerate(states):
    ax.plot([sb_b2[s], sb_sel[s]], [i, i], color=GRID, lw=2, zorder=1)
ax.scatter([sb_b2[s] for s in states], y, s=46, color=ORANGE, label="B2 uniform midterm swing",
           zorder=3, edgecolor="white", linewidth=1.5)
ax.scatter([sb_sel[s] for s in states], y, s=46, color=BLUE, label="LightGBM (selected)",
           zorder=3, edgecolor="white", linewidth=1.5)
ax.axvline(0, color=INK2, lw=1)
ax.set_yticks(y, states)
ax.set_xlabel("Average error in county margin (points), negative = Democrats underestimated")
ax.legend(loc="lower right", fontsize=8.5)
title(ax, "Both systems underestimated Democrats in 11 of 12 states, and the model's misses varied more",
      f"The state level part accounts for {res['decomposition_selected']['mse_share_state']:.0%} "
      "of the selected model's squared error.")
fig.tight_layout()
fig.savefig(C.FIGURES / "f2_state_shock.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- F3 robustness LOSO
lo = rob[rob.test == "leave one state out"].copy()
lo["state"] = lo.variant.str.replace("without ", "")
lo = lo.sort_values("rel_gain_vs_B2")
fig, ax = plt.subplots(figsize=(8, 4.0))
ax.axvspan(0.10, 0.2, color="#eaf2fc", zorder=0)
ax.text(0.105, len(lo) - 0.6, "pre-registered\nacceptance zone", fontsize=8, color=BLUE, va="top")
ax.axvline(0, color=INK2, lw=1)
ax.scatter(lo.rel_gain_vs_B2, range(len(lo)), s=40, color=BLUE, zorder=3, edgecolor="white", linewidth=1.5)
main = rob[rob.test == "main result"].rel_gain_vs_B2.iloc[0]
ax.axvline(main, color=BLUE, lw=1, ls="--")
ax.text(main - 0.004, len(lo) - 0.6, f"all 12 states: {main:+.1%}", color=BLUE, fontsize=8, ha="right", va="top")
ax.set_yticks(range(len(lo)), ["drop " + s for s in lo.state])
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_xlabel("MAE gain of the selected model over B2 (positive = model better)")
ax.set_xlim(-0.2, 0.2)
title(ax, "The rejection holds when any single state is removed",
      "Only dropping Texas flips the sign, and even then the gain (+6.0%) misses the 10% bar.")
fig.tight_layout()
fig.savefig(C.FIGURES / "f3_leave_one_state_out.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- F4 education pattern
pat = pd.read_csv(C.TABLES / "diagnostic_swing_by_education.csv")
act = pat[pat.year == "2026"].iloc[0]
prd = pat[pat.year == "2026 predicted"].iloc[0]
cats = ["low BA+", "mid BA+", "high BA+"]
fig, ax = plt.subplots(figsize=(7, 3.8))
x = np.arange(3)
ax.bar(x - 0.17, [act[f"swing_{c}"] for c in cats], 0.32, color=INK2, label="Actual 2026 swing")
ax.bar(x + 0.17, [prd[f"swing_{c}"] for c in cats], 0.32, color=BLUE, label="Selected model, predicted")
for xi, c in zip(x, cats):
    ax.text(xi - 0.17, act[f"swing_{c}"] + 0.3, f"{act[f'swing_{c}']:+.1f}", ha="center", fontsize=8.5)
    ax.text(xi + 0.17, prd[f"swing_{c}"] + 0.3, f"{prd[f'swing_{c}']:+.1f}", ha="center", fontsize=8.5)
ax.set_xticks(x, ["Lowest third\n% bachelor's+", "Middle third", "Highest third\n% bachelor's+"])
ax.set_ylabel("Swing toward Democrats vs 2024\n(margin pts, county average)")
ax.set_ylim(0, 20)
ax.legend(loc="upper center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, -0.2))
title(ax, "The model missed both the size and the education gradient of the swing",
      "Within-state rank correlation of predicted vs actual swing: median "
      f"{json.loads((C.TABLES / 'robustness_summary.json').read_text())['median_within_state_spearman']:.2f}")
fig.tight_layout()
fig.savefig(C.FIGURES / "f4_education_pattern.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- F5 statewide-known upper bound
p2 = post["P2_statewide_known_2026"]
labels = ["B1 persistence", "B2 uniform midterm swing", "LightGBM (selected)"]
without = [mae26["B1 persistence"], mae26["B2 uniform midterm swing"], mae26["LightGBM (selected)"]]
withs = [p2["mae_B1_plus_state"], p2["mae_B2_plus_state"], p2["mae_selected_plus_state"]]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
yy = np.arange(3)
ax.barh(yy + 0.18, without, 0.34, color="#c9c9c9", label="As forecast")
ax.barh(yy - 0.18, withs, 0.34, color=INK2, label="If the statewide result were known")
for i in range(3):
    ax.text(without[i] + 0.2, i + 0.18, f"{without[i]:.1f}", va="center", fontsize=8.5)
    ax.text(withs[i] + 0.2, i - 0.18, f"{withs[i]:.1f}", va="center", fontsize=8.5)
ax.set_yticks(yy, labels)
ax.invert_yaxis()
ax.set_xlabel("Mean absolute error, county margin (pts)")
ax.legend(loc="upper center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, -0.22))
title(ax, "A good statewide estimate is worth more than any county model",
      "Post-hoc upper bound: replace each system's statewide level with the true result.")
fig.tight_layout()
fig.savefig(C.FIGURES / "f5_statewide_known.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- F6 error map
geo = json.loads((C.RAW / "geo" / "geojson-counties-fips.json").read_text())
err = pred.set_index("county_fips").error_margin_pp
polys, vals, watch = [], [], []
for f in geo["features"]:
    fid = f["id"]
    if fid not in err.index:
        continue
    g = f["geometry"]
    rings = [g["coordinates"][0]] if g["type"] == "Polygon" else [pp[0] for pp in g["coordinates"]]
    for r in rings:
        polys.append(np.array(r))
        vals.append(err[fid])
        watch.append(bool(pred.set_index("county_fips").on_watchlist.get(fid, False)))
cmap = LinearSegmentedColormap.from_list("div", ["#6a4ce2", "#f2f2f2", "#f47230"])  # neutral: not party colors
lim = 30
norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
fig, ax = plt.subplots(figsize=(10, 5.4))
pc = PolyCollection(polys, array=np.clip(vals, -lim, lim), cmap=cmap, norm=norm,
                    edgecolor="white", linewidth=0.15)
ax.add_collection(pc)
wp = [pp for pp, w_ in zip(polys, watch) if w_]
ax.add_collection(PolyCollection(wp, facecolor="none", edgecolor=INK, linewidth=0.9))
ax.autoscale_view()
ax.set_aspect(1.25)
ax.axis("off")
cb = fig.colorbar(pc, ax=ax, shrink=0.6, pad=0.01)
cb.set_label("Forecast minus actual Democratic margin (pts)\npurple = forecast too low, orange = too high", fontsize=8.5)
ax.set_title("Where the frozen model missed in 2026 (black outline = its 50-county watchlist)",
             loc="left", fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(C.FIGURES / "f6_error_map.png", bbox_inches="tight")
plt.close(fig)
print("figures written:", sorted(p.name for p in C.FIGURES.glob("*.png")))
