# Decision, deviation and experiment log

## Timeline
| Date (2026) | Decision | Evidence / reason |
|---|---|---|
| Nov 11 | Proposal: county two-party Senate share; desk watchlist; B1/B2 baselines; 10% rejection rule; 2026 as primary test | Signed proposal and team contract |
| Dec 2 | **Data:** Senate history from Heideman v1.0.0 (MEDSL's county Senate file covers 2022 only) | Coverage 2010-2022, checksum verified against the publisher |
| Dec 2 | **Data:** 2026 test = Pushbuild CC0 snapshot; 12 states with a D-vs-R Senate race and full county coverage | ID dropped (no Democratic nominee); IL, KS, MI, NJ, NV, NY, WI incomplete in the snapshot |
| Dec 2 | **Deviation:** news sentiment (GDELT) dropped; Experiment 3 became a feature-group ablation | GDELT not reachable in our build environment and county geocoding too sparse to trust in the time left |
| Dec 2 | **Deviation:** BLS unemployment and generic-ballot polls dropped; B2 uses the historical midterm swing against the president's party | Keeps every input public before the decision moment with no third-party poll licensing; documented as a limitation |
| Dec 2 | **Leakage rule:** ACS release E−2 for election E; 2010 flagged and used only for sensitivity | ACS 5-year year Y is published in December of Y+1 |
| Dec 2 | **Backtest + selection** (script 02): LightGBM beats Ridge by 8.9% on 2022 (≥5% rule) → selected | `outputs/tables/experiments_backtest_2022.csv` |
| Dec 2 | **Ablation:** Senate-history group dropped (2022 MAE 5.03 without vs 5.38 with); ACS kept (5.81 without) | same table |
| Dec 2 | **Freeze:** commit `5bee92b` pushed to `main` and branch `model-freeze-v1` before any 2026 scoring | git history |
| Dec 2 | **2026 test:** rejected on all three rules | `outputs/tables/test_2026_results.json` |
| Dec 2 | **Post-hoc:** inflation-safe income tested and rejected as the cause (11.82 vs 11.70) | `outputs/tables/posthoc_2026.json` |
| Dec 2 | **Recommendation:** B2 ranking + statewide estimate; model advisory | Evidence above |

## What would have changed our approach (stated in advance)
* If the model had beaten B2 by ≥10% with a CI excluding zero and higher precision@50, it would have been
  the recommended system. It did not, so the recommendation switched to B2.
* If a nonlinear model had not beaten the best linear model by ≥5% on 2022, Ridge would have been frozen
  instead. (Ridge also fails the 2026 rules: 10.41 vs 10.60, a 1.8% gain.)

## Experiment record (2022 backtest; train 2014+2018; identical split, features and seed)
| ID | Change tested | Hypothesis | Result | Decision |
|---|---|---|---|---|
| B1 | Persistence | reference | MAE 5.92, P@50 0.24 | baseline |
| B2 | Uniform midterm swing | reference to beat | MAE 7.04, P@50 0.34 | baseline |
| E1a | Ridge, all features, sign interactions | demographics + history explain county swing | 5.91, 0.36 | best linear |
| E1b | Lasso | sparsity helps | 6.07, 0.38 | not kept |
| E2a | GAM (splines) | nonlinear education/density effects | 6.97, 0.36 | not kept |
| E2b | LightGBM | interactions with region/partisanship | 5.38, 0.48 | selected (8.9% > Ridge) |
| E3a | LightGBM − ACS | demographics add value | 5.81 (worse) | ACS kept |
| E3b | LightGBM − Senate history | split-ticket history adds value | 5.03 (better) | history dropped |
| E3c | LightGBM, presidential only | minimal model | 5.61 | reference |

Hyper-parameters were chosen by 5-fold cross-validation grouped by state inside the training years
(LightGBM: 300 trees, 7 leaves, min 100 per leaf, learning rate 0.03, L1 loss).

## Note on `selected_model.json`
`backtest_2022.selected_rel_gain_vs_B2` (0.235) is computed for LightGBM with all features, before the
ablation step; the frozen specification (without Senate history) has 2022 MAE 5.03, a 28.5% gain over B2
(`ablation_mae.no_history`).

## Integrity notes
* The 2026 raw file was in the repository before the freeze, and the team knew the national headline result
  from the news. No 2026 county result was read by any model-selection code: `02_backtest_2022.py` builds
  the panel with `include_2026=False`, and the only post-freeze code change (making model factories picklable)
  reproduces the backtest table byte-for-byte on the compared columns.
* Git tags cannot be pushed from our AI build environment; the immutable release `v1.0-final` was created
  in the GitHub web interface by a team member (see README).
