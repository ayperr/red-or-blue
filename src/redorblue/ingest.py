"""Read the raw sources and return tidy county-level tables.

All shares are Democratic two-party shares, D / (D + R), in [0, 1].
"""

import re

import numpy as np
import pandas as pd

from . import config as C

DEM_LABELS = {"DEM", "DEMOCRATIC", "DEMOCRAT", "D", "DFL"}
REP_LABELS = {"REP", "REPUBLICAN", "R"}


# ---------------------------------------------------------------- Heideman
def load_heideman() -> pd.DataFrame:
    df = pd.read_csv(
        C.RAW / "heideman" / "us_county_results_summary.csv",
        dtype={"county_fips": str, "state_fips": str},
    )
    df["county_fips"] = df["county_fips"].str.zfill(5)
    return df


def president_shares(h: pd.DataFrame) -> pd.DataFrame:
    p = h[h.office == "president"].copy()
    p = p[(p.dem_votes + p.rep_votes) > 0]
    p["share"] = p.dem_votes / (p.dem_votes + p.rep_votes)
    return p[["year", "state_po", "county_fips", "county_name", "share",
              "dem_votes", "rep_votes", "total_votes"]]


def senate_shares(h: pd.DataFrame, corrected: bool = False) -> pd.DataFrame:
    """Regular Senate general elections (Heideman excludes specials).
    State-years without both a D and an R nominee are dropped (e.g. UT 2022).

    corrected=True applies the data corrections found by the independent audit (Dec 2):
    GA 2022 in Heideman is the December runoff -> replaced by the November general (MEDSL);
    LA 2014 is the December runoff -> dropped (November was an all-party primary);
    state-years where third-party/independent candidates took > 30% statewide are not
    D-vs-R contests -> dropped (ME 2018, FL 2010). The frozen pipeline uses corrected=False."""
    s = h[h.office == "senate"].copy()
    if corrected:
        s = _apply_corrections(s)
    st = s.groupby(["year", "state_po"])[["dem_votes", "rep_votes"]].sum()
    contested = st[(st.dem_votes > 0) & (st.rep_votes > 0)].index
    s = s.set_index(["year", "state_po"]).loc[lambda d: d.index.isin(contested)].reset_index()
    s = s[(s.dem_votes + s.rep_votes) > 0]
    s["share"] = s.dem_votes / (s.dem_votes + s.rep_votes)
    s["source"] = "heideman_v1.0.0"
    return s[["year", "state_po", "county_fips", "county_name", "share",
              "dem_votes", "rep_votes", "total_votes", "source"]]


def _apply_corrections(s: pd.DataFrame) -> pd.DataFrame:
    s = s.copy()
    st = s.groupby(["year", "state_po"])[["other_votes", "total_votes"]].sum()
    third = st[st.other_votes / st.total_votes > C.MAX_THIRD_PARTY_SHARE].index
    drop = set(third) | {(2014, "LA"), (2022, "GA")}
    s = s[~s.set_index(["year", "state_po"]).index.isin(drop)]
    ga = _medsl_general("GA", 2022)
    return pd.concat([s, ga], ignore_index=True)


def _medsl_general(state: str, year: int) -> pd.DataFrame:
    m = pd.read_csv(C.RAW / "medsl" / "senate_2022.csv", dtype=str)
    m = m[(m.state_po == state) & (m["stage"] == "GEN") & (m["special"] == "False")]
    m["votes"] = pd.to_numeric(m.candidatevotes, errors="coerce").fillna(0)
    det = m.party_detailed.fillna("").str.upper()
    m["grp"] = np.where(det.str.contains("DEMOCRAT"), "dem", np.where(det.str.contains("REPUBLICAN"), "rep", "other"))
    m["county_fips"] = pd.to_numeric(m.county_fips, errors="coerce").astype("Int64").astype(str).str.zfill(5)
    g = m.pivot_table(index=["county_fips", "county_name"], columns="grp", values="votes", aggfunc="sum",
                      fill_value=0).reset_index()
    return pd.DataFrame({"year": year, "office": "senate", "state_po": state, "county_fips": g.county_fips,
                         "county_name": g.county_name.str.title(), "dem_votes": g.dem, "rep_votes": g.rep,
                         "other_votes": g.other, "total_votes": g.dem + g.rep + g.other})


# ---------------------------------------------------------------- 2026
def _norm(name: str) -> str:
    n = str(name).upper()
    n = re.sub(r"\b(COUNTY|PARISH)\b", "", n)
    n = n.replace("SAINT ", "ST ").replace("STE ", "STE ")
    n = re.sub(r"[^A-Z]", "", n)
    return n


def county_lookup(h: pd.DataFrame) -> pd.DataFrame:
    """Name -> FIPS lookup from the 2024 presidential rows."""
    p = h[(h.office == "president") & (h.year == 2024)][["state_po", "county_fips", "county_name"]]
    p = p.drop_duplicates()
    p["key"] = p.county_name.map(_norm)
    return p


def load_2026(h: pd.DataFrame, states=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """2026 Senate results by county from the pinned Pushbuild snapshot.
    Returns (results, match_report)."""
    states = states or C.TEST_STATES_2026
    look = county_lookup(h)
    rows, report = [], []
    for st in states:
        d = pd.read_csv(C.RAW / "pushbuild" / f"{st.lower()}.csv", dtype=str)
        c = d[(d.level == "county")
              & d.contest.str.contains("senat", case=False, na=False)
              & ~d.contest.str.contains("state senat|district", case=False, na=False)].copy()
        c["votes"] = pd.to_numeric(c.votes, errors="coerce").fillna(0)
        c["party_u"] = c.party.str.upper().str.strip()
        c["dem"] = np.where(c.party_u.isin(DEM_LABELS), c.votes, 0)
        c["rep"] = np.where(c.party_u.isin(REP_LABELS), c.votes, 0)
        for col in ("precinctsReporting", "precinctsTotal"):
            c[col] = pd.to_numeric(c[col], errors="coerce")
        g = c.groupby("county").agg(
            dem_votes=("dem", "sum"), rep_votes=("rep", "sum"),
            total_votes=("votes", "sum"),
            prec_rep=("precinctsReporting", "max"), prec_tot=("precinctsTotal", "max"),
            source_url=("sourceUrl", "first"), fetched=("fetchedAt", "max"),
        ).reset_index()
        g["key"] = g.county.map(_norm)
        lk = look[look.state_po == st]
        m = g.merge(lk[["key", "county_fips", "county_name"]], on="key", how="left")
        report.append({"state_po": st, "counties_2026": len(g),
                       "matched": int(m.county_fips.notna().sum()),
                       "expected_2024": len(lk),
                       "unmatched": "; ".join(m.loc[m.county_fips.isna(), "county"].tolist())})
        m = m[m.county_fips.notna()].copy()
        m["state_po"] = st
        m["year"] = 2026
        m["share"] = m.dem_votes / (m.dem_votes + m.rep_votes)
        m["incomplete_count"] = (m.prec_rep < m.prec_tot).fillna(False)
        m["source"] = "pushbuild_6bc4020"
        rows.append(m)
    res = pd.concat(rows, ignore_index=True)
    res = res[(res.dem_votes + res.rep_votes) > 0]
    keep = ["year", "state_po", "county_fips", "county_name", "share", "dem_votes",
            "rep_votes", "total_votes", "incomplete_count", "source", "source_url", "fetched"]
    return res[keep], pd.DataFrame(report)


# ---------------------------------------------------------------- ACS
def load_acs() -> pd.DataFrame | None:
    path = C.RAW / "acs" / "acs_features.csv"
    if not path.exists():
        return None
    a = pd.read_csv(path, dtype={"fips": str})
    a["fips"] = a.fips.str.zfill(5)
    a["log_income"] = np.log(a.median_hh_income.where(a.median_hh_income > 0))
    a = a.rename(columns={"fips": "county_fips", "election_year": "year"})
    return a[["county_fips", "year", "acs_year", "acs_leak_flag"] + C.ACS_FEATURES]


# ---------------------------------------------------------------- MEDSL cross-check
def medsl_crosscheck(sen: pd.DataFrame) -> pd.DataFrame:
    """Compare Heideman 2022 Senate county shares with the independent MEDSL file."""
    m = pd.read_csv(C.RAW / "medsl" / "senate_2022.csv", dtype=str)
    m = m[(m["stage"] == "GEN") & (m["special"] == "False")]
    m["votes"] = pd.to_numeric(m.candidatevotes, errors="coerce").fillna(0)
    m["county_fips"] = pd.to_numeric(m.county_fips, errors="coerce").astype("Int64").astype(str).str.zfill(5)
    m = m[m.county_fips != "0<NA>"]
    # MEDSL's party_simplified mislabels some Democratic nominees as OTHER (e.g. MD, IL 2022);
    # fall back to party_detailed so the cross-check compares like with like.
    det = m.party_detailed.fillna("").str.upper()
    m["party_x"] = m.party_simplified
    m.loc[det.str.contains("DEMOCRAT"), "party_x"] = "DEMOCRAT"
    m.loc[det.str.contains("REPUBLICAN"), "party_x"] = "REPUBLICAN"
    g = m.pivot_table(index=["state_po", "county_fips"], columns="party_x",
                      values="votes", aggfunc="sum", fill_value=0).reset_index()
    g = g[(g.get("DEMOCRAT", 0) + g.get("REPUBLICAN", 0)) > 0]
    g["share_medsl"] = g.DEMOCRAT / (g.DEMOCRAT + g.REPUBLICAN)
    h = sen[sen.year == 2022][["state_po", "county_fips", "share"]]
    j = h.merge(g[["county_fips", "share_medsl"]], on="county_fips", how="inner")
    j["abs_diff_pp"] = 100 * (j.share - j.share_medsl).abs()
    return j
