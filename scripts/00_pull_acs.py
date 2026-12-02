"""
Pull county-level ACS 5-year demographics for the Red or Blue? capstone.

Leakage rule: each election only gets the ACS release that was public BEFORE
its decision moment (7 days before Election Day). ACS 5-year year Y is released
in December of Y+1, so an election in year E uses ACS year E-2.
  2014 -> ACS 2012, 2018 -> ACS 2016, 2022 -> ACS 2020, 2026 -> ACS 2024
2010 has no compliant release (first ACS 5-year = 2009, released Dec 2010),
so it is pulled with a leak flag and should be dropped or used only in a
sensitivity check.

Usage (key is read from the environment, never hard-coded or committed):
    export CENSUS_API_KEY=your_key        # PowerShell: $env:CENSUS_API_KEY="your_key"   cmd: set CENSUS_API_KEY=your_key
    pip install requests pandas
    python scripts/00_pull_acs.py

Outputs (all in data/raw/acs/):
    acs5_<year>.csv          raw API response, one row per county (not committed; hashes in MANIFEST.json)
    acs_features.csv         derived features keyed by fips + election_year (committed)
    MANIFEST.json            URL, retrieval time, row count, SHA-256 per raw file

The committed acs_features.csv and MANIFEST.json were produced on Dec 2, 2026 by an earlier copy
of this script run from a team member's Downloads folder (hence relative Windows paths in the
manifest); the variables, years and derivations are identical.
"""

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE = "https://api.census.gov/data/{year}/acs/acs5"

# election year -> (ACS 5-year vintage, leak flag)
VINTAGES = {
    2010: (2009, True),
    2014: (2012, False),
    2018: (2016, False),
    2022: (2020, False),
    2026: (2024, False),
}

# Variables with stable codes across 2009-2024
CORE_VARS = {
    "B01003_001E": "pop_total",
    "B01002_001E": "median_age",
    "B19013_001E": "median_hh_income",
    "B03002_001E": "race_universe",
    "B03002_003E": "nh_white",
    "B03002_004E": "nh_black",
    "B03002_012E": "hispanic",
    "B25003_001E": "occupied_units",
    "B25003_002E": "owner_occupied",
    "B17001_001E": "poverty_universe",
    "B17001_002E": "below_poverty",
    "B05002_001E": "nativity_universe",
    "B05002_013E": "foreign_born",
}

# Education: B15003 exists from 2012; 2009 needs B15002 (by sex)
EDU_B15003 = {
    "B15003_001E": "edu_universe",
    "B15003_022E": "edu_ba",
    "B15003_023E": "edu_ma",
    "B15003_024E": "edu_prof",
    "B15003_025E": "edu_phd",
}
EDU_B15002 = {"B15002_001E": "edu_universe"}
EDU_B15002.update({f"B15002_0{n}E": f"edu_m{n}" for n in (15, 16, 17, 18)})
EDU_B15002.update({f"B15002_0{n}E": f"edu_f{n}" for n in (32, 33, 34, 35)})

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "acs"
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "acs"


def fetch(year: int, variables: dict, key: str) -> tuple[pd.DataFrame, str]:
    params = {
        "get": "NAME," + ",".join(variables),
        "for": "county:*",
        "in": "state:*",
        "key": key,
    }
    url = BASE.format(year=year)
    for attempt in range(3):
        r = requests.get(url, params=params, timeout=60)
        if r.status_code == 200:
            break
        time.sleep(2 * (attempt + 1))
    else:
        sys.exit(f"ACS {year}: HTTP {r.status_code}: {r.text[:300]}")
    rows = r.json()
    df = pd.DataFrame(rows[1:], columns=rows[0])
    df = df.rename(columns=variables)
    # URL without the key, for the provenance log
    public_url = f"{url}?get=NAME,{','.join(variables)}&for=county:*&in=state:*"
    return df, public_url


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df["fips"] = df["state"].str.zfill(2) + df["county"].str.zfill(3)
    num_cols = [c for c in df.columns if c not in ("NAME", "state", "county", "fips")]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        # Census uses large negative sentinels (e.g. -666666666) for missing
        df.loc[df[c] < 0, c] = np.nan
    return df


def derive(df: pd.DataFrame, acs_year: int) -> pd.DataFrame:
    if acs_year >= 2012:
        ba_plus = df[["edu_ba", "edu_ma", "edu_prof", "edu_phd"]].sum(axis=1, min_count=1)
    else:
        cols = [c for c in df.columns if c.startswith("edu_m") or c.startswith("edu_f")]
        ba_plus = df[cols].sum(axis=1, min_count=1)

    def pct(num, den):
        return np.where(den > 0, 100 * num / den, np.nan)

    return pd.DataFrame({
        "fips": df["fips"],
        "county_name": df["NAME"],
        "pop_total": df["pop_total"],
        "log_pop": np.log(df["pop_total"].where(df["pop_total"] > 0)),
        "median_age": df["median_age"],
        "median_hh_income": df["median_hh_income"],
        "pct_ba_plus": pct(ba_plus, df["edu_universe"]),
        "pct_nh_white": pct(df["nh_white"], df["race_universe"]),
        "pct_nh_black": pct(df["nh_black"], df["race_universe"]),
        "pct_hispanic": pct(df["hispanic"], df["race_universe"]),
        "pct_owner_occ": pct(df["owner_occupied"], df["occupied_units"]),
        "pct_poverty": pct(df["below_poverty"], df["poverty_universe"]),
        "pct_foreign_born": pct(df["foreign_born"], df["nativity_universe"]),
    })


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    key = os.environ.get("CENSUS_API_KEY")
    if not key:
        sys.exit("Set CENSUS_API_KEY in your environment first (see the docstring).")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest, frames = [], []
    for election_year, (acs_year, leak) in VINTAGES.items():
        edu = EDU_B15003 if acs_year >= 2012 else EDU_B15002
        df, public_url = fetch(acs_year, {**CORE_VARS, **edu}, key)
        df = clean(df)
        raw_path = RAW_DIR / f"acs5_{acs_year}.csv"
        df.to_csv(raw_path, index=False)

        feats = derive(df, acs_year)
        feats.insert(1, "election_year", election_year)
        feats.insert(2, "acs_year", acs_year)
        feats.insert(3, "acs_leak_flag", leak)
        frames.append(feats)

        manifest.append({
            "file": str(raw_path),
            "source": "U.S. Census Bureau, American Community Survey 5-year estimates",
            "url": public_url,
            "acs_year": acs_year,
            "used_for_election": election_year,
            "leak_flag": leak,
            "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "rows": len(df),
            "sha256": sha256(raw_path),
        })
        print(f"ACS {acs_year} -> election {election_year}: {len(df):,} counties"
              + ("  [LEAK FLAG]" if leak else ""))

    out = pd.concat(frames, ignore_index=True)
    out_path = OUT_DIR / "acs_features.csv"
    out.to_csv(out_path, index=False)
    (RAW_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))

    # Quick quality report for the README / feasibility section
    print(f"\nWrote {out_path} ({len(out):,} rows)")
    print("Missing share by feature (all years):")
    print(out.drop(columns=["fips", "county_name"]).isna().mean().round(4)
          .loc[lambda s: s > 0].to_string() or "  none")
    dupes = out.duplicated(["fips", "election_year"]).sum()
    print(f"Duplicate fips-year rows: {dupes}")


if __name__ == "__main__":
    main()
