"""Build the county x midterm modeling panel.

Every feature for election year E is known at the decision moment (E - 7 days):
presidential results from E-2 and E-6, Senate history strictly before E, and the
ACS 5-year release that was public before E (see scripts/00_pull_acs.py).
The target (the E Senate result) never enters a feature.
"""

import numpy as np
import pandas as pd

from . import config as C
from . import ingest


def _pres_wide(pres: pd.DataFrame) -> pd.DataFrame:
    return pres.pivot_table(index="county_fips", columns="year", values="share")


def _pres_votes(pres: pd.DataFrame) -> pd.DataFrame:
    return pres.pivot_table(index="county_fips", columns="year", values="total_votes")


def _senate_dev_rel(sen_hist: pd.DataFrame, pres: pd.DataFrame) -> pd.DataFrame:
    """County split-ticket tendency: (Senate share - presidential share of the same or
    previous presidential year), demeaned within state-year so the statewide candidate
    effect is removed. One row per county x Senate year."""
    pw = _pres_wide(pres)
    out = []
    for yr, g in sen_hist.groupby("year"):
        py = yr if yr % 4 == 0 else yr - 2
        if py not in pw.columns:
            continue
        g = g.copy()
        g["pres_ref"] = g.county_fips.map(pw[py])
        g = g[g.pres_ref.notna()]
        g["dev"] = g.share - g.pres_ref
        g["dev_rel"] = g.dev - g.groupby("state_po").dev.transform("mean")
        out.append(g[["year", "county_fips", "dev_rel"]])
    return pd.concat(out, ignore_index=True)


def build_panel(include_2026: bool = True, corrected: bool = False) -> tuple[pd.DataFrame, dict]:
    h = ingest.load_heideman()
    pres = ingest.president_shares(h)
    sen = ingest.senate_shares(h, corrected=corrected)
    log = {}

    targets = [sen[sen.year.isin([y for y in C.MIDTERMS if y != C.TEST_YEAR])]]
    if include_2026:
        s26, rep = ingest.load_2026(h)
        targets.append(s26)
        log["match_2026"] = rep
    tgt = pd.concat(targets, ignore_index=True)

    pw, pv = _pres_wide(pres), _pres_votes(pres)
    # statewide presidential share at E-2
    st = pres.groupby(["year", "state_po"])[["dem_votes", "rep_votes"]].sum()
    st_share = (st.dem_votes / (st.dem_votes + st.rep_votes)).rename("state_pres_prev")

    dev = _senate_dev_rel(sen, pres)

    rows = []
    for E, g in tgt.groupby("year"):
        g = g.copy()
        g["pres_prev"] = g.county_fips.map(pw[E - 2])
        g["pres_prev2"] = g.county_fips.map(pw[E - 6])
        g["pres_trend"] = g.pres_prev - g.pres_prev2
        g["log_pres_votes"] = np.log(g.county_fips.map(pv[E - 2]))
        g["state_pres_prev"] = [st_share.get((E - 2, s), np.nan) for s in g.state_po]
        # most recent Senate race in the county within the 6 years before E
        d = dev[(dev.year < E) & (dev.year >= E - 6)].sort_values("year")
        last = d.groupby("county_fips").dev_rel.last()
        g["sen_dev_rel"] = g.county_fips.map(last)
        g["has_sen_dev"] = g.sen_dev_rel.notna().astype(int)
        g["sen_dev_rel"] = g.sen_dev_rel.fillna(0.0)
        g["sign"] = C.PRESIDENT_SIGN[E]
        rows.append(g)
    panel = pd.concat(rows, ignore_index=True)

    n0 = len(panel)
    panel = panel.dropna(subset=["pres_prev", "pres_trend", "log_pres_votes", "state_pres_prev"])
    log["dropped_no_pres_history"] = n0 - len(panel)

    acs = ingest.load_acs()
    if acs is None:
        raise FileNotFoundError("data/raw/acs/acs_features.csv missing: run scripts/00_pull_acs.py")
    n1 = len(panel)
    panel = panel.merge(acs, on=["county_fips", "year"], how="inner")
    log["dropped_no_acs_match"] = n1 - len(panel)
    n2 = len(panel)
    panel = panel.dropna(subset=C.ACS_FEATURES)
    log["dropped_acs_missing"] = n2 - len(panel)

    panel["swing"] = panel.share - panel.pres_prev            # model target
    panel["incomplete_count"] = panel.get("incomplete_count", False)
    panel["incomplete_count"] = panel.incomplete_count.fillna(False).astype(bool)
    panel["state_year"] = panel.state_po + "_" + panel.year.astype(str)
    log["rows_by_year"] = panel.groupby("year").size().to_dict()
    log["states_by_year"] = panel.groupby("year").state_po.nunique().to_dict()
    assert not panel.duplicated(["county_fips", "year"]).any(), "duplicate county-year rows"
    return panel.reset_index(drop=True), log


FEATURES = C.ELECTORAL_FEATURES + C.ACS_FEATURES
