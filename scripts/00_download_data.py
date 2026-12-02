"""Step 0 (optional): re-download the public raw files from their pinned URLs and verify
SHA-256 against data/checksums.json. The repository already contains these files, so
this only proves where they came from.

    python scripts/00_download_data.py            # verify only
    python scripts/00_download_data.py --fetch    # re-download, then verify

MEDSL files come from Harvard Dataverse (manual download, see data/DATA.md) and the
ACS file from scripts/00_pull_acs.py (needs a free Census API key); both are
verified but not fetched here.
"""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
items = json.loads((ROOT / "data" / "checksums.json").read_text())
fetch = "--fetch" in sys.argv
ok = True
for it in items:
    p = ROOT / it["path"]
    if fetch and it["url"].startswith("https://") and "manual" not in it["url"] and "api.census.gov" not in it["url"]:
        p.parent.mkdir(parents=True, exist_ok=True)
        print("downloading", it["url"])
        urllib.request.urlretrieve(it["url"], p)
    good = p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == it["sha256"]
    ok &= good
    print(("OK   " if good else "FAIL ") + it["path"])
sys.exit(0 if ok else 1)
