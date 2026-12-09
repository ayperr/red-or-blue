# Red or Blue? Forecasting County-Level Midterm Senate Results

**Team RedOrBlue** · Ayper Seyyedbaily · Randall Brown · Emile Moyson
MBAAI Capstone, IE New York College · Fall 2026

**Stakeholder and decision.** A newsroom election-desk editor picks, **7 days before Election Day**, a
**watchlist of 50 counties** for reporter deployment, local polling and election-night coverage.
The system forecasts each county's Democratic two-party share in that state's U.S. Senate race,
with an 80% interval and the probability that the county **flips** or posts a **top-10% swing**,
and ranks counties into the watchlist.

**Result in one line.** The LightGBM model we selected on the 2022 backtest (error 5.03 vs 7.04 for the
swing baseline there, 29% lower) was **rejected by the rules we fixed before the test, on the sealed 2026 test**:
county-margin error 11.7 pts vs 10.6 for the uniform midterm-swing rule (B2), precision@50 0.84 vs 0.96.
The state-level part of the error (the size of the wave in each state) accounts for 76% of its squared error.
An **extended model comparison** (support vector machines, k-means county types, neural networks) on a
president's-party representation, with its selection rule pushed before its selection was committed, and the selection pushed before the
2026 scoring script was committed, found no candidate that beat B2 by the 5% bar (best: SVR, 2.9%), so the simple rule stands.

**Recommendation, now tested on real data.** Shift each county's last presidential result so that every state
matches its **final pre-election polling average** (`--state-estimates`). On 2026 with real poll averages this
cuts county error from 10.6 to **5.2 pts** (gain 51%, state-clustered 95% CI 43-58%) and raises precision@50 from
0.96 to **0.98**, passing all three rejection rules; no county model anchored the same way improves on it materially.
Full write-up: the submitted PDF `RedOrBlue_Capstone_Final_Package.pdf` (not stored here; rebuild it from `report/` with
`python report/make_tables.py`, then `latexmk -pdf main.tex` inside `report/`).

---

## Quick start (fresh clone, about 20 minutes)

```bash
git clone https://github.com/ayperr/red-or-blue.git
cd red-or-blue
git checkout v1.0-final            # the immutable release named in the submission
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt   # macOS: run `brew install libomp` first (LightGBM needs OpenMP)
python run_all.py                  # steps 1-12, the demo and the tests
python scripts/check_headline.py   # compares the headline numbers with the report
```

`run_all.py` (steps 1-12) regenerates every table in `outputs/tables/`, every figure in `outputs/figures/`, the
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
| 2 | `scripts/02_backtest_2022.py` | Baselines + experiments E1-E3 on 2022; selection by the rules fixed in advance | `experiments_backtest_2022.csv`, `outputs/models/selected_model.json` |
| 3 | `scripts/03_test_2026.py` | Sealed 2026 test of the frozen choice; rejection rules; slices | `test_2026_*`, `outputs/predictions/` |
| 4 | `scripts/04_robustness.py` | Leave-one-state-out, data subsets, training window, seeds, weighting, drift, source check | `robustness_2026.csv`, `diagnostic_*` |
| 5 | `scripts/05_posthoc.py` | Post-hoc diagnoses (not eligible for selection) | `posthoc_2026.json` |
| 6 | `scripts/06_figures.py` | Report figures | `outputs/figures/*.png` |
| 7 | `scripts/07_audit_corrected_rerun.py` | Repeats selection + 2026 test on data corrected after the independent audit | `audit_corrected_rerun.json` |
| 8 | `scripts/08_grid_sensitivity.py` | Repeats the 2022 selection with hyper-parameter grids extended past their edges | `grid_sensitivity_2022.json` |
| 9 | `scripts/09_selection_stability.py` | Leave-one-midterm-out selection and a bootstrap CI for the 2022 selection gain | `selection_stability.json` |
| 10 | `scripts/10_v2_selection.py` | Extended comparison: six candidates, leave-one-midterm-out selection (2026 never loaded) | `v2_selection_lomo.csv`, `outputs/models/v2_selected.json` |
| 11 | `scripts/11_v2_test_2026.py` | Extended comparison scored once on 2026; every system anchored to real final poll averages | `v2_test_2026_*`, `v2_poll_error_by_state.csv` |
| 12 | `scripts/12_v2_figures.py` | Figures for the extended comparison and the real-poll test | `f7_v2_selection.png`, `f8_real_poll_anchor.png` |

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

## Extended model comparison

Rules: `docs/PREREGISTRATION_v2.md` (commit `62e8c1e`, pushed before the selection was committed; the extension
was run after the main test). The selection analysis showed the models see a Republican president in only one training
year, so they cannot learn the swing against the president's party. The extension describes every county from the
president's party's point of view and
adds the previous race for the same Senate seat. Six candidates, selected by leave-one-midterm-out (2014, 2018, 2022;
selection committed in `e985473` before the 2026 scoring script was committed; the selection script never reads 2026):

| Candidate | Mean held-out MAE | vs B2 | Years better than B2 | 2026 MAE (exploratory) | 2026 P@50 |
|---|---|---|---|---|---|
| B2 swing rule | 9.60 | – | – | 10.60 | 0.96 |
| SVR, RBF kernel | **9.32** | +2.9% | 2 of 3 | 11.52 | 0.88 |
| Neural network, MLP | 9.84 | −2.6% | 1 | 11.92 | 0.48 |
| Ridge | 9.94 | −3.5% | 1 | 8.93 | 0.94 |
| k-means county types | 10.15 | −5.7% | 0 | 10.64 | 0.96 |
| LightGBM | 10.28 | −7.1% | 1 | 13.81 | 0.82 |

The best candidate missed the 5% bar, so **the simple rule stands** and no model is promoted. The 2026 column is reported for
transparency and was not used for any choice. Ridge happened to score best on 2026, but it ranked third of the five models in selection,
so promoting it now would be tuning on the test.

**Real-poll anchored test.** Each system was anchored to PollCheck's final pre-election averages (eve of the election,
six days after our decision moment; Virginia is a site estimate) and scored with the same rejection rules against unanchored B2:

| System, anchored to real polls | 2026 MAE | Gain vs B2 (95% CI) | P@50 | 80% coverage | Passes rules |
|---|---|---|---|---|---|
| **B2 = B1 (recommended)** | **5.23** | **+51% (43% to 58%)** | **0.98** | 0.70 | **yes** |
| k-means county types (not selected) | 5.19 | +51% | 0.98 | 0.75 | yes |
| LightGBM, aligned (not selected) | 5.13 | +52% | 0.80 | 0.73 | no (P@50) |
| SVR (best candidate) | 5.93 | +44% | 0.58 | 0.67 | no |
| Ridge (not selected) | 5.68 | +46% | 0.72 | 0.67 | no |
| MLP (not selected) | 6.68 | +37% | 0.36 | 0.60 | no |
| Main model, LightGBM (frozen) | 5.92 | +44% | 0.64 | 0.65 | no |

With only the 11 states that have a real poll average, B2 anchored scores 5.14 (gain 52%). The polls themselves
under-stated the Democratic margin by 4.8 pts on average (mean absolute error 5.5), which is why the anchored 80%
intervals, which assume the statewide estimate is right, covered 70% instead of 80%.

## Repository map

```
data/raw/        pinned raw inputs (Heideman v1.0.0, Pushbuild 2026 snapshot, MEDSL, ACS, county shapes)
data/checksums.json   SHA-256, URL, source and licence for every raw file
data/DATA.md     provenance, permissions and use restrictions
data/demo/       demo input without results
src/redorblue/   package
scripts/         pipeline steps 00-12
report/          LaTeX source of the evidence package (build: latexmk -pdf report/main.tex)
outputs/         tables, figures, predictions, frozen model, demo outputs
docs/DECISIONS.md   decision and deviation log, experiment record
MODEL_CARD.md    intended use, non-use, limitations
AI_USE.md        detailed AI-use and verification record
CONTRIBUTIONS.md individual contribution statements
```

## Licences and citation
Code: MIT. Data keep their own terms (see `data/DATA.md`): Heideman (2026) county results CC BY 4.0,
doi:10.5281/zenodo.22976553; Pushbuild 2026 results CC0; MEDSL CC0; ACS public domain; PollCheck polling averages cited with attribution.
