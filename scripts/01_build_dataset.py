"""Step 1: verify raw-data checksums, build the modeling panel, write data-audit tables.

    python scripts/01_build_dataset.py
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from redorblue import config as C, features, ingest  # noqa: E402

C.PROCESSED.mkdir(parents=True, exist_ok=True)
C.TABLES.mkdir(parents=True, exist_ok=True)

# 1. checksums
bad = []
for item in json.loads((C.ROOT / "data" / "checksums.json").read_text()):
    p = C.ROOT / item["path"]
    if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != item["sha256"]:
        bad.append(item["path"])
if bad:
    sys.exit(f"Checksum mismatch or missing file: {bad}. Run scripts/00_download_data.py")
print("checksums: all raw files verified")

# 2. panel without 2026 targets (the sealed test set is only loaded in step 3)
panel, log = features.build_panel(include_2026=False)
panel.to_csv(C.PROCESSED / "panel_2010_2022.csv", index=False)
print("panel 2010-2022:", log["rows_by_year"])

# 3. data audit
_, log26 = features.build_panel(include_2026=True)
log26["match_2026"].to_csv(C.TABLES / "audit_2026_county_match.csv", index=False)

h = ingest.load_heideman()
x = ingest.medsl_crosscheck(ingest.senate_shares(h))
x.groupby("state_po").abs_diff_pp.agg(["size", "mean", "max"]).round(3).to_csv(
    C.TABLES / "audit_medsl_crosscheck_2022.csv")

cov = pd.DataFrame({
    "year": list(log26["rows_by_year"].keys()),
    "counties": list(log26["rows_by_year"].values()),
    "states": [log26["states_by_year"][y] for y in log26["rows_by_year"]],
})
cov.to_csv(C.TABLES / "audit_coverage.csv", index=False)
audit = {
    "dropped_no_pres_history": log26["dropped_no_pres_history"],
    "dropped_no_acs_match": log26["dropped_no_acs_match"],
    "dropped_acs_missing": log26["dropped_acs_missing"],
    "medsl_crosscheck_counties": int(len(x)),
    "medsl_crosscheck_mean_abs_diff_pp": round(float(x.abs_diff_pp.mean()), 3),
    "medsl_crosscheck_share_exact": round(float((x.abs_diff_pp < 0.01).mean()), 3),
    "match_2026_rate": round(float(log26["match_2026"].matched.sum() / log26["match_2026"].counties_2026.sum()), 4),
}
(C.TABLES / "audit_summary.json").write_text(json.dumps(audit, indent=2))
print(json.dumps(audit, indent=2))
