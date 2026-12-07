"""Compare the headline numbers you just reproduced with the ones in the report, and print your machine details
for the sign-off row in AI_USE.md. Run after `python run_all.py`:

    python scripts/check_headline.py
"""
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "outputs" / "tables"

res = json.loads((T / "test_2026_results.json").read_text())
mae = {r["system"]: r["margin_mae_pp"] for r in res["summary"]}
p50 = {r["system"]: r["precision_at_50"] for r in res["summary"]}
v2 = json.loads((ROOT / "outputs" / "models" / "v2_selected.json").read_text())
anch = json.loads((T / "v2_test_2026_results.json").read_text())["anchored_real_polls_2026"]
a = next(r for r in anch if r["system"].startswith("B2 anchored") and r["states"].startswith("all"))

checks = [  # (what, reproduced, value in the report)
    ("v1 LightGBM, 2026 county error (points)", round(mae["Selected"], 2), 11.70),
    ("B2 swing rule, 2026 county error (points)", round(mae["B2"], 2), 10.60),
    ("v1 LightGBM, precision at 50", round(p50["Selected"], 2), 0.84),
    ("B2 swing rule, precision at 50", round(p50["B2"], 2), 0.96),
    ("Extended comparison selection", v2["selected"], "B2"),
    ("B2 anchored to real polls, 2026 county error", round(a["margin_mae_pp"], 2), 5.23),
    ("B2 anchored to real polls, precision at 50", round(a["precision_at_50"], 2), 0.98),
]
ok = True
for what, got, want in checks:
    same = got == want
    ok &= same
    print(f"{'MATCH' if same else 'DIFFERENT':9}  {what}: {got}  (report: {want})")

try:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
except FileNotFoundError:  # git installed but not on this window's PATH
    commit = "unknown (run: git rev-parse --short HEAD)"
print()
print("All headline numbers match the report." if ok else "Some numbers differ: send this output to the team.")
print(f"For your sign-off row: commit {commit or 'unknown'}, {platform.system()} {platform.release()}, Python {sys.version.split()[0]}")
