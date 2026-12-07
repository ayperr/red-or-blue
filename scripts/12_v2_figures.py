"""Step 12: figures for the extended model comparison and the real-poll test (PNG, 200 dpi).

    python scripts/12_v2_figures.py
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

from redorblue import config as C  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 200,
})
NAMES = {"B2": "B2 swing rule", "V2-R": "Ridge", "V2-K": "k-means county types", "V2-S": "SVR (RBF kernel)",
         "V2-G": "LightGBM", "V2-N": "Neural network (MLP)"}


def title(ax, t, sub):
    ax.set_title(t, loc="left", fontsize=12, fontweight="bold", color=INK, pad=20)
    ax.text(0, 1.025, sub, transform=ax.transAxes, fontsize=9, color=INK2)


# ---------------------------------------------------------------- F7 v2 selection
lomo = pd.read_csv(C.TABLES / "v2_selection_lomo.csv").sort_values("mae_mean", ascending=False)
b2 = lomo.set_index("candidate").loc["B2", "mae_mean"]
fig, ax = plt.subplots(figsize=(8, 4.3))
y = np.arange(len(lomo))
for yr, mk in zip([2014, 2018, 2022], ["o", "s", "^"]):
    ax.scatter(lomo[f"mae_{yr}"], y, marker=mk, s=34, facecolor="white", edgecolor=INK2, linewidth=1.1,
               zorder=3, label=f"held out {yr}")
ax.scatter(lomo.mae_mean, y, s=95, color=[ORANGE if c == "B2" else BLUE for c in lomo.candidate], zorder=4,
           edgecolor="white", linewidth=2, label="mean of 3 years")
ax.axvline(b2, color=ORANGE, lw=1.2, ls="--", zorder=2)
ax.axvline(0.95 * b2, color=INK2, lw=1.0, ls=":", zorder=2)
ax.text(b2 + 0.05, len(lomo) - 0.45, "B2", color=INK, fontsize=8.5)
ax.text(0.95 * b2 - 0.05, len(lomo) - 0.45, "needed: 5% better", color=INK, fontsize=8.5, ha="right")
for yi, m in zip(y, lomo.mae_mean):
    ax.text(m, yi + 0.3, f"{m:.2f}", ha="center", fontsize=8.5, color=INK)
ax.set_yticks(y, [NAMES[c] for c in lomo.candidate])
ax.set_xlabel("County-margin error, points (leave one midterm out)")
ax.set_ylim(-0.6, len(lomo) - 0.1)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8.5, ncol=4)
title(ax, "No model in the extended comparison beats the swing rule by 5%",
      "Each midterm held out in turn; 2026 never loaded. Best: SVR, 2.9% better than B2.")
fig.tight_layout()
fig.savefig(C.FIGURES / "f7_v2_selection.png")
plt.close(fig)

# ---------------------------------------------------------------- F8 real-poll anchored test
res = json.loads((C.TABLES / "v2_test_2026_results.json").read_text())
un = {r["system"]: r["margin_mae_pp"] for r in res["exploratory_candidates_2026"]}
an = {r["system"].replace(" anchored to polls", "").replace(" (= B1 anchored)", ""): r["margin_mae_pp"]
      for r in res["anchored_real_polls_2026"] if r["states"].startswith("all")}
v1_un = json.loads((C.TABLES / "test_2026_results.json").read_text())
v1_un = {r["system"]: r["margin_mae_pp"] for r in v1_un["summary"]}["Selected"]
rows = [("B2 swing rule (= B1 once anchored)", un["B2"], an["B2"]),
        ("Main model, LightGBM (frozen)", v1_un, an["v1 LightGBM"]),
        ("SVR (best of extended comparison)", un["V2-S"], an["V2-S"])]
fig, ax = plt.subplots(figsize=(8, 3.7))
y = np.arange(len(rows))[::-1]
h = 0.36
for yi, (lab, u, a) in zip(y, rows):
    ax.barh(yi + h / 2 + 0.01, u, height=h, color=INK2, alpha=0.35, edgecolor="white", linewidth=2)
    ax.barh(yi - h / 2 - 0.01, a, height=h, color=BLUE, edgecolor="white", linewidth=2)
    ax.text(u + 0.15, yi + h / 2, f"{u:.1f}", va="center", fontsize=9, color=INK)
    ax.text(a + 0.15, yi - h / 2, f"{a:.1f}", va="center", fontsize=9, color=INK)
ax.set_yticks(y, [r[0] for r in rows])
ax.set_xlabel("County-margin error on 2026, points (1,236 counties)")
ax.set_xlim(0, 14)
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[Patch(color=INK2, alpha=0.35, label="no statewide input"),
                   Patch(color=BLUE, label="anchored to final poll averages")],
          loc="upper center", bbox_to_anchor=(0.4, -0.22), fontsize=8.5, ncol=2)
title(ax, "Anchoring to real 2026 polls halves the error",
      "Counties shifted so each state matches its final poll average (VA = estimate).")
fig.tight_layout()
fig.savefig(C.FIGURES / "f8_real_poll_anchor.png")
plt.close(fig)
print("figures written")
