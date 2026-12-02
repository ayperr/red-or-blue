# Red or Blue? Forecasting County-Level Midterm Senate Results

**Team RedOrBlue** · Ayper Seyyedbaily · Randall Brown · Emile Moyson
MBAAI Capstone, IE New York College · Fall 2026

**Stakeholder and decision.** A newsroom election-desk editor picks, **7 days before Election Day**, a
**watchlist of 50 counties** for reporter deployment, local polling and election-night coverage.
The system forecasts each county's Democratic two-party share in that state's U.S. Senate race,
with an 80% interval and the probability that the county **flips** or posts a **top-10% swing**,
and ranks counties into the watchlist.

**Result in one line.** The LightGBM model we selected on the 2022 backtest (error 5.03 vs 7.04 for the
swing baseline there, 29% lower) was **rejected by our pre-registered rules on the sealed 2026 test**:
county-margin error 11.7 pts vs 10.6 for the uniform midterm-swing rule (B2), precision@50 0.84 vs 0.96.
The state-level part of the error (the size of the wave in each state) accounts for 76% of its squared
error. **Recommendation:** the desk should shift each county's last presidential result so that every state
matches its own statewide polling estimate (`--state-estimates`; once anchored, the swing rule and persistence
give identical forecasts, so the poll does all the work at state level); the county model stays advisory
until it beats B2 in a second cycle. Full write-up: `RedOrBlue_Capstone_Final_Package.pdf` (submitted on Blackboard).

---

## Quick start (fresh clone, about 10 minutes)

```bash
git clone https://github.com/ayperr/red-or-blue.git
cd red-or-blue
git checkout v1.0-final            # the immutable release named in the submission
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py                  # steps 1-9, the demo and the tests
```

`run_all.py` (steps 1-9) regenerates every table in `outputs/tables/`, every figure in `outputs/figures/`, the
predictions in `outputs/predictions/` and the demo files in `outputs/demo/`, then runs `pytest`.
The headline numbers to check are in `outputs/tables/test_2026_results.json`. No API key and no
internet connection are needed: all raw data are in the repository and verified by SHA-256.

Tested with Python 3.13 on Linux; requires Python 3.12+ (numpy 2.5 needs 3.12). Package versions are pinned in
`requirements.txt`; `requirements-lock.txt` pins every transitive package of the tested environment. A fresh clone into a clean virtual environment reproduces every CSV, JSON and the saved
model byte-for-byte (checked Dec 2, 2026); PNG figures can differ slightly in rendering (a few pixels); their content is identical.

## Live demo

```bash
# forecast a new election from a county feature file that has NO results in it
PYTHONPATH=src python -m redorblue.predict --input data/demo/new_election_input_no_results.csv --states GA NC
# compare with the frozen model, smaller watchlist
PYTHONPATH=src python -m redorblue.predict --input data/demo/new_election_input_no_results.csv --states TX --method model --top 15
```
(Windows PowerShell: `$env:PYTHONPATH="src"` first, then `python -m redorblue.predict ...`)

Each run prints the top of the watchlist and caution flags, and writes to `outputs/demo/`:
`forecast_*.csv` (every county), `watchlist_*.csv` (top N) and `map_*.html` (interactive county map;
hover shows forecast margin, 80% interval, event probability, rank and cautions; needs a browser with
internet for the Plotly script). If the input file also contains the actual result (`share`), the run
scores itself (e.g. `--input data/processed/features_2026.csv`).

`--method b2` (default) is the evidence-backed system after the 2026 test; `--method model` runs the
frozen LightGBM for comparison. `--state-estimates FILE` (CSV: `state_po,dem_share`) anchors each state's
forecasts to the desk's statewide two-party estimate, the recommended configuration (anchored, B2 and
persistence give the same forecast, because a uniform shift cancels within each state):
```bash
PYTHONPATH=src python -m redorblue.predict --input data/demo/new_election_input_no_results.csv --states GA NC --state-estimates data/demo/ILLUSTRATIVE_state_estimates_GA_NC.csv
```
(the values in that file are made up for the demo, not real polls). The map loads Plotly and its base map from the
internet; pre-generate maps and keep screenshots for an offline presentation. The demo input is the 2026 county data with
results removed, i.e. what the desk had on Oct 27, 2026. Output is for internal coverage planning only, not for
publication as a forecast.

### Demo input schema
One row per county: `county_fips` (5-digit), `county_name`, `state_po`, `year`, `sign`
(+1 if the president is a Republican, -1 if a Democrat), `pres_prev` (county Democratic two-party share
in the last presidential election), and the model features `log_pres_votes`, `state_pres_prev`,
`log_pop`, `median_age`, `log_income`, `pct_ba_plus`, `pct_nh_white`, `pct_nh_black`, `pct_hispanic`,
`pct_owner_occ`, `pct_poverty`, `pct_foreign_born` (definitions in `data/DATA.md`).

## Pipeline

| Step | Script | What it does | Main outputs |
|---|---|---|---|
| 0 | `scripts/00_pull_acs.py` | Pulls ACS 5-year county data (needs free Census key; already done, output committed) | `data/raw/acs/` |
| 0 | `scripts/00_download_data.py` | Verifies (or `--fetch` re-downloads) raw files against SHA-256 | console |
| 1 | `scripts/01_build_dataset.py` | Builds the leakage-safe county x midterm panel; data audit | `data/processed/panel_2010_2022.csv`, `outputs/tables/audit_*` |
| 2 | `scripts/02_backtest_2022.py` | Baselines + experiments E1-E3 on 2022; pre-registered selection | `experiments_backtest_2022.csv`, `outputs/models/selected_model.json` |
| 3 | `scripts/03_test_2026.py` | Sealed 2026 test of the frozen choice; rejection rules; slices | `test_2026_*`, `outputs/predictions/` |
| 4 | `scripts/04_robustness.py` | Leave-one-state-out, data subsets, training window, seeds, weighting, drift, source check | `robustness_2026.csv`, `diagnostic_*` |
| 5 | `scripts/05_posthoc.py` | Post-hoc diagnoses (not eligible for selection) | `posthoc_2026.json` |
| 6 | `scripts/06_figures.py` | Report figures | `outputs/figures/*.png` |
| 7 | `scripts/07_audit_corrected_rerun.py` | Repeats selection + 2026 test on data corrected after the independent audit | `audit_corrected_rerun.json` |
| 8 | `scripts/08_grid_sensitivity.py` | Repeats the 2022 selection with hyper-parameter grids extended past their edges | `grid_sensitivity_2022.json` |
| 9 | `scripts/09_selection_stability.py` | Leave-one-midterm-out selection and a bootstrap CI for the 2022 selection gain | `selection_stability.json` |

Code lives in `src/redorblue/` (`config.py` holds every contract parameter; `ingest.py`,
`features.py`, `models.py`, `metrics.py`, `evaluate.py`, `predict.py`). Tests: `tests/test_pipeline.py`
(checksums, unique keys, 100% 2026 county match, no target leakage, model frozen before test, reported
numbers reproduce from the predictions file, demo runs).

## Evaluation contract (fixed in the proposal, Nov 11, 2026)

* **Unit / moment:** one county, 7 days before Election Day; only information public then.
* **Split:** train 2014 + 2018 → choose on 2022 → refit 2014-2022 → score once on 2026.
  The choice was committed and pushed (`5bee92b`, branch `model-freeze-v1`) before any 2026 scoring.
* **Primary metric:** mean absolute error of county two-party margin (pts).
* **Decision metric:** precision@50 = share of the 50 watchlist counties that flipped vs the last
  presidential winner or had a top-10% swing.
* **Secondary:** 80% interval coverage (target 75-85%), error slices, state vs county error split.
* **Rejection rules:** reject if 2026 MAE is not ≥10% below B2, if precision@50 does not beat B2, or if
  the state-clustered bootstrap 95% CI of the gain includes zero. Nonlinear model kept only if ≥5% better
  than the best linear model on 2022. A feature group is dropped if removing it does not raise 2022 MAE.

## Results

| System | 2022 MAE | 2026 MAE | 2026 precision@50 | 2026 80% coverage |
|---|---|---|---|---|
| B1 persistence (last presidential result) | 5.92 | 15.75 | 0.60 | 0.44 |
| B2 uniform midterm swing | 7.04 | **10.60** | **0.96** | 0.77 |
| Ridge, all features | 5.91 | 10.41 | 0.94 | 0.99 |
| **LightGBM (selected on 2022)** | **5.03** | 11.70 | 0.84 | 0.74 |

2026 gain of the selected model vs B2: **−10.4%** (state-clustered bootstrap 95% CI −37% to +20%) →
**rejected**. Vs B1: +25.7% (CI +5.8% to +47.9%). See `docs/DECISIONS.md` and the PDF for the full
evidence, robustness checks and failure analysis.

**Independent AI code audit (Dec 2).** A separate Claude agent, without access to our reasoning, re-read the code and found no leakage and reproduced every output, but
flagged that two training targets are December runoffs (GA 2022, LA 2014) and two contests were not D-vs-R
(ME 2018, FL 2010). Repeating the whole procedure on corrected data (`scripts/07_audit_corrected_rerun.py`)
selects the same model and rejects it again: 2026 MAE 11.75 vs 10.32 for B2 (gain −13.8%), precision@50 0.80 vs 0.96.

## Repository map

```
data/raw/        pinned raw inputs (Heideman v1.0.0, Pushbuild 2026 snapshot, MEDSL, ACS, county shapes)
data/checksums.json   SHA-256, URL, source and licence for every raw file
data/DATA.md     provenance, permissions and use restrictions
data/demo/       demo input without results
src/redorblue/   package
scripts/         pipeline steps 00-09
outputs/         tables, figures, predictions, frozen model, demo outputs
docs/DECISIONS.md   decision and deviation log, experiment record
MODEL_CARD.md    intended use, non-use, limitations
AI_USE.md        detailed AI-use and verification record
CONTRIBUTIONS.md individual contribution statements
```

## Licences and citation
Code: MIT. Data keep their own terms (see `data/DATA.md`): Heideman (2026) county results CC BY 4.0,
doi:10.5281/zenodo.22976553; Pushbuild 2026 results CC0; MEDSL CC0; ACS public domain.
