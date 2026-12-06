"""Reproduce every reported number, table and figure in order (about 18 minutes).

    python run_all.py            # steps 1-12 + demo + tests
    python run_all.py --skip-tests
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
steps = [
    ["scripts/01_build_dataset.py"],
    ["scripts/02_backtest_2022.py"],
    ["scripts/03_test_2026.py"],
    ["scripts/04_robustness.py"],
    ["scripts/05_posthoc.py"],
    ["scripts/06_figures.py"],
    ["scripts/07_audit_corrected_rerun.py"],
    ["scripts/08_grid_sensitivity.py"],
    ["scripts/09_selection_stability.py"],
    ["scripts/10_v2_selection.py"],
    ["scripts/11_v2_test_2026.py"],
    ["scripts/12_v2_figures.py"],
    ["-m", "redorblue.predict", "--input", "data/demo/new_election_input_no_results.csv"],
]
for s in steps:
    print(f"\n=== python {' '.join(s)}", flush=True)
    subprocess.run([sys.executable, *s], cwd=ROOT, env=env, check=True)
if "--skip-tests" not in sys.argv:
    print("\n=== pytest", flush=True)
    subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=ROOT, env=env, check=True)
print("\nDone. Compare outputs/tables/test_2026_results.json with the report.")
