"""Data-integrity, leakage and reproducibility tests.  Run:  pytest -q"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from redorblue import config as C, features, ingest  # noqa: E402


@pytest.fixture(scope="module")
def panel():
    p, log = features.build_panel(include_2026=True)
    return p, log


def test_raw_checksums():
    for item in json.loads((ROOT / "data" / "checksums.json").read_text()):
        p = ROOT / item["path"]
        assert p.exists(), item["path"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == item["sha256"], item["path"]


def test_unique_county_year(panel):
    p, _ = panel
    assert not p.duplicated(["county_fips", "year"]).any()
    assert p.county_fips.str.len().eq(5).all()


def test_all_2026_counties_matched(panel):
    _, log = panel
    m = log["match_2026"]
    assert (m.matched == m.counties_2026).all()


def test_targets_in_range(panel):
    p, _ = panel
    assert p.share.between(0, 1).all() and p.pres_prev.between(0, 1).all()


def test_no_target_leakage(panel):
    """Features must come from before the election: presidential share is E-2,
    ACS release is at least 2 years old for every training/test year (2010 flagged)."""
    p, _ = panel
    pres = ingest.president_shares(ingest.load_heideman())
    for E in (2014, 2018, 2022, 2026):
        g = p[p.year == E].head(50)
        ref = pres[pres.year == E - 2].set_index("county_fips").share
        assert np.allclose(g.pres_prev.to_numpy(), ref.loc[g.county_fips].to_numpy())
    acs = p.groupby("year")[["acs_year", "acs_leak_flag"]].first()
    for E in (2014, 2018, 2022, 2026):
        assert acs.loc[E, "acs_year"] <= E - 2 and not acs.loc[E, "acs_leak_flag"]
    assert bool(acs.loc[2010, "acs_leak_flag"])
    target_cols = {"share", "swing", "dem_votes", "rep_votes", "total_votes"}
    assert not target_cols & set(features.FEATURES)


def test_model_frozen_before_test():
    sel = json.loads((C.MODELS / "selected_model.json").read_text())
    assert sel["frozen_before_2026"] and 2026 not in sel["train_years_final"]


def test_reported_numbers_reproduce():
    """The predictions file must reproduce the headline metric in the results file."""
    pred = pd.read_csv(C.PREDICTIONS / "forecast_2026_senate_counties.csv")
    res = json.loads((C.TABLES / "test_2026_results.json").read_text())
    sel = next(r for r in res["summary"] if r["system"] == "Selected")
    mae = 200 * np.mean(np.abs(pred.forecast_dem_share - pred.actual_dem_share))
    assert abs(mae - sel["margin_mae_pp"]) < 0.01


def test_demo_runs(tmp_path):
    from redorblue import predict
    predict.main(["--input", str(ROOT / "data" / "demo" / "new_election_input_no_results.csv"),
                  "--states", "GA", "--out", str(tmp_path)])
    assert (tmp_path / "watchlist_2026_b2_GA.csv").exists()
    w = pd.read_csv(tmp_path / "watchlist_2026_b2_GA.csv")
    assert len(w) == C.WATCHLIST_SIZE


def test_statewide_known_matches_state_totals(panel):
    """The 'statewide result known' adjustment makes every state's vote-weighted forecast exact."""
    from redorblue import metrics as M
    p, _ = panel
    t = p[p.year == 2026].reset_index(drop=True)
    adj = M.statewide_known(t, t.pres_prev.to_numpy())
    w = t.dem_votes + t.rep_votes
    for st, g in t.assign(adj=adj, w=w).groupby("state_po"):
        assert abs(np.average(g.adj, weights=g.w) - np.average(g.share, weights=g.w)) < 1e-3


def test_audit_corrections_only_touch_flagged_races():
    p0, _ = features.build_panel(include_2026=False)
    p1, _ = features.build_panel(include_2026=False, corrected=True)
    k0 = set(zip(p0.year, p0.state_po))
    k1 = set(zip(p1.year, p1.state_po))
    assert k0 - k1 == {(2014, "LA"), (2018, "ME"), (2010, "FL")}
    g0 = p0[(p0.year == 2022) & (p0.state_po == "GA")].set_index("county_fips").share
    g1 = p1[(p1.year == 2022) & (p1.state_po == "GA")].set_index("county_fips").share
    assert len(g1) == 159 and (g0 - g1.loc[g0.index]).abs().max() > 0.01


def test_v2_representation_round_trip(panel):
    """The president-aligned target maps back to the forecast share exactly."""
    from redorblue import v2
    p = v2.add_v2_features(panel[0][panel[0].year.isin([2014, 2018, 2022, 2026])].reset_index(drop=True))
    sign = p.year.map(C.PRESIDENT_SIGN).to_numpy()
    back = p.pres_prev.to_numpy() - sign * p.t.to_numpy()
    assert np.allclose(back, p.share.to_numpy())
    assert "t" not in v2.ALL_FEATURES and "share" not in v2.ALL_FEATURES


def test_v2_selection_never_loaded_2026():
    """v2 selection reads only the 2010-2022 panel, was committed before the 2026 script, and follows the rule."""
    src = (ROOT / "scripts" / "10_v2_selection.py").read_text()
    assert "panel_2010_2022.csv" in src and "include_2026" not in src and "features_2026" not in src
    sel = json.loads((C.MODELS / "v2_selected.json").read_text())
    passed = sel["gain_vs_B2"] >= 0.05 and sel["years_beating_B2"] >= 2
    assert sel["selected"] == (sel["best_candidate"] if passed else "B2")
    assert sel["2026_loaded"] is False
