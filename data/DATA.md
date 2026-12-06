# Data: sources, provenance, permissions and use restrictions

All files are public, aggregate, county-level records. **No personal data** is used.
Every raw file is listed with its URL, licence and SHA-256 in `data/checksums.json` and verified by
`scripts/01_build_dataset.py` and the tests.

| Role | File(s) | Source | Version / retrieved | Licence and permission | Notes |
|---|---|---|---|---|---|
| Training targets 2010-2022, presidential history 2000-2024 | `raw/heideman/us_county_results_summary.csv` (+ `SOURCES.csv`, `us_county_results_gaps.csv`) | Heideman, P. (2026). *U.S. county-level election results: President, U.S. House and U.S. Senate, 1990-2024*, v1.0.0, doi:10.5281/zenodo.22976553, GitHub release | v1.0.0; SHA-256 matches the publisher's `SHA256SUMS.txt` | CC BY 4.0 for the compilation (attribution given here). Underlying state records keep their own terms; some states' site terms are restrictive or unstated (see the publisher's `license_status` column). We use only factual vote counts, for non-commercial academic analysis, with attribution | 48 contiguous states; specials excluded. **Audit finding:** GA 2022 and LA 2014 are the December runoffs, not the November general; ME 2018 (independent won) and FL 2010 (31% independent) are not D-vs-R contests. Corrected in a sensitivity rerun (step 7); verdict unchanged |
| 2026 test targets | `raw/pushbuild/{ar,co,fl,ga,ia,id,la,mn,nc,oh,sc,tx,va}.csv` | Pushbuild, *US 2026 general election results by state and county*, GitHub, commit `6bc40209` | Snapshot as of 2026-11-06 11:32 PM ET (unofficial) | CC0 1.0. Figures come from each state's official results feed (source URL in every row) | Unofficial: some counties were still counting (flagged; tested in robustness). ID loaded but excluded (no Democratic nominee) |
| Independent cross-check | `raw/medsl/senate_2022.csv`, `raw/medsl/countypres_2000-2024.csv` | MIT Election Data + Science Lab, Harvard Dataverse | downloaded 2026-12-02 | CC0 1.0 | Used only to verify Heideman; not a model input |
| Demographic features | `raw/acs/acs_features.csv`, `raw/acs/MANIFEST.json` | U.S. Census Bureau, ACS 5-year estimates via `api.census.gov` (`scripts/00_pull_acs.py`) | ACS 2009, 2012, 2016, 2020, 2024; retrieved 2026-12-02 | U.S. government work, public domain; Census API terms (free key, never committed) | Raw per-year file hashes and API URLs (without key) in `MANIFEST.json` |
| Final pre-election Senate polling averages (v2 anchored test only) | `raw/polls/pollcheck_final_2026_senate.csv` (+ `SOURCE.md`) | PollCheck, *2026 Midterm Results: Final Polling Averages vs Results*, https://www.pollcheck.com/midterms-2026/results | page as of 2026-11-28; transcribed by hand 2026-12-05/06 | Factual figures, cited with attribution, academic evaluation only | Eve-of-election averages (about Nov 2), six days after the Oct 27 decision moment. Virginia is a site estimate, not a poll average (flagged, reported separately). Not a model input: used only to anchor statewide levels in step 11 |
| Map shapes | `raw/geo/geojson-counties-fips.json` | plotly/datasets (Census cartographic boundaries) | master, 2026-12-02 | MIT; boundaries public domain | Demo map and report map only |

## Feature timing (leakage control)
For an election in year E, every feature is public before the decision moment (E − 7 days):

| Feature | Definition | Known from |
|---|---|---|
| `pres_prev` | County Democratic two-party share, presidential election E−2 | E−2 |
| `log_pres_votes` | log of total presidential votes, E−2 | E−2 |
| `state_pres_prev` | Statewide Democratic two-party share, presidential E−2 | E−2 |
| `sign` | +1 Republican president, −1 Democratic president | E−2 |
| ACS features | `log_pop`, `median_age`, `log_income` (log median household income, nominal), `pct_ba_plus` (bachelor's or higher, age 25+), `pct_nh_white`, `pct_nh_black`, `pct_hispanic`, `pct_owner_occ`, `pct_poverty`, `pct_foreign_born` | ACS 5-year release E−2 (published Dec of E−1) |
| `pres_trend`, `sen_dev_rel` (dropped by ablation) | Presidential change E−6→E−2; county split-ticket tendency in the last Senate race (state-demeaned) | before E |

2010 has no compliant ACS release (first 5-year release was 2009, published Dec 2010), so 2010 carries a
leak flag and is used only in a sensitivity check. The target (the E Senate result) never enters a feature
(`tests/test_pipeline.py::test_no_target_leakage`).

## Data audit (from `outputs/tables/`)
* Panel: 2010: 1,988 counties / 31 states; 2014: 2,115 / 30; 2018: 1,800 / 30; 2022: 2,021 / 31; 2026: 1,236 / 12.
* 2026 name-to-FIPS match: 1,236 of 1,236 counties (100%).
* Heideman vs MEDSL, 2022 Senate, 1,999 counties: mean absolute difference 0.075 pts of two-party share;
  86% identical. The first comparison showed 51-pt differences in MD and IL: MEDSL's `party_simplified`
  labels the Democratic nominee "OTHER" there; using `party_detailed` resolves it.
* Independent audit: Heideman's GA 2022 Senate rows equal MEDSL's runoff (difference 0.000 pts) rather than the
  November general (0.75 pts), which explains the residual GA gap in the cross-check above; LA 2014 is also the
  runoff. See `outputs/tables/audit_corrected_rerun.json`.
* Missingness after joins: 1 county dropped for missing presidential history; 0 for ACS.
* Out-of-range features in 2026: 229 of 1,236 counties have a feature outside the training 1st-99th
  percentile (most often income: 86 counties); they are flagged in the evaluation predictions file and, for
  `--method model`, in the demo.

## Use restrictions
* County aggregates only; the system must not be used to profile, target or persuade individual voters or
  demographic groups, or to support turnout suppression.
* Not a statement about who should win; no endorsement.
* The polling file is a hand transcription of a web page; anyone re-using it should re-check it against the source.
* Unofficial 2026 counts can change; certified results should replace them for any public claim.
* Attribution required for Heideman (CC BY 4.0).
