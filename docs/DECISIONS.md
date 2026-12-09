# Decision, deviation and experiment log

## Timeline
| Date (2026) | Decision | Evidence / reason |
|---|---|---|
| Nov 11 | Proposal: county two-party Senate share; desk watchlist; B1/B2 baselines; rejection rules (a)-(c) and the 5% nonlinear rule; 2026 as primary test | `docs/proposal_2026-11-11_as_submitted_unsigned.pdf` (signed copy on Blackboard). Written 8 days after Election Day (Nov 3), when unofficial results were public; no model had been scored on any 2026 county |
| Dec 2 | **Data:** Senate history from Heideman v1.0.0 (MEDSL's county Senate file covers 2022 only) | Coverage 2010-2022, checksum verified against the publisher |
| Dec 2 | **Data:** 2026 test = Pushbuild CC0 snapshot; 12 states with a D-vs-R Senate race and full county coverage | ID dropped (no Democratic nominee); IL, KS, MI, NJ had a 2026 Senate race but incomplete county data in the snapshot |
| Dec 2 | **Deviation:** news sentiment (GDELT) dropped; Experiment 3 became a feature-group ablation | GDELT not reachable in our build environment and county geocoding too sparse to trust in the time left |
| Dec 2 | **Deviation:** BLS unemployment and generic-ballot polls dropped; B2 uses the historical midterm swing against the president's party | Keeps every input public before the decision moment with no third-party poll licensing; documented as a limitation |
| Dec 2 | **Rules added before the freeze:** feature-group ablation rule (drop a group if removing it does not raise 2022 MAE) and the B2 definition (historical midterm swing, no polls) | Fixed before `02_backtest_2022.py` ran; not part of the Nov 11 proposal |
| Dec 2 | **Leakage rule:** ACS release E−2 for election E; 2010 flagged and used only for sensitivity | ACS 5-year year Y is published in December of Y+1 |
| Dec 2 | **Backtest + selection** (script 02): LightGBM beats Ridge by 8.9% on 2022 (≥5% rule) → selected | `outputs/tables/experiments_backtest_2022.csv` |
| Dec 2 | **Ablation:** electoral-history group (Senate split-ticket + presidential trend) dropped (2022 MAE 5.03 without vs 5.38 with); ACS kept (5.81 without) | same table |
| Dec 2 | **Freeze:** commit `5bee92b` pushed to `main` and branch `model-freeze-v1` before any 2026 scoring | git history |
| Dec 2 | **2026 test:** rejected on all three rules | `outputs/tables/test_2026_results.json` |
| Dec 2 | **Post-hoc:** inflation-safe income tested and rejected as the cause (11.82 vs 11.70) | `outputs/tables/posthoc_2026.json` |
| Dec 2 | **Recommendation:** B2 ranking + statewide estimate; model advisory | Evidence above |
| Dec 2 | **Independent AI code audit** (a separate Claude agent, no access to our reasoning): no leakage, every output reproduced; 5 major and 14 minor findings (below) | Audit report summarized in `AI_USE.md` |
| Dec 2 | **Independent AI content review** (another separate Claude agent): checked claims against outputs and requirements; fixes listed in `AI_USE.md` |
| Dec 2 | **Fixes:** `.gitattributes` for Windows checksums; Python 3.12+; vote-weighted 'statewide known' analysis; corrected-data rerun (step 7) | `audit_corrected_rerun.json`, `posthoc_2026.json` |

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
| E3b | LightGBM − electoral history (Senate split-ticket + presidential trend) | history adds value | 5.03 (better) | history dropped |
| E3c | LightGBM, presidential only | minimal model | 5.61 | reference |

Hyper-parameters were chosen by 5-fold cross-validation grouped by state inside the training years
(LightGBM: 300 trees, 7 leaves, min 100 per leaf, learning rate 0.03, L1 loss).

## Note on `selected_model.json`
`backtest_2022.selected_rel_gain_vs_B2` (0.235) is computed for LightGBM with all features, before the
ablation step; the frozen specification (without the electoral-history group) has 2022 MAE 5.03, a 28.5% gain over B2
(`ablation_mae.no_history`).

## Deviations from the Nov 11 proposal (all made Dec 2, before the freeze)
| Proposal | Final | Why |
|---|---|---|
| B1 = each county repeats its 2022 midterm share | B1 = last presidential share (E−2) | Comparable across every midterm in the panel; the prior midterm share is missing where no Senate race was held |
| B2 = 2022 share + national generic-ballot change | B2 = last presidential share + historical midterm swing against the president's party | No licensed generic-ballot history reachable; keeps inputs public at the decision moment |
| Baseline watchlist = 50 closest predicted margins | Every system ranked by its own P(flip or large swing) | One ranking rule for all systems, so precision@50 compares like with like |
| Rule (c): paired bootstrap, 1,000 county resamples | State-clustered bootstrap, 2,000 resamples | County errors within a state share the candidate effect; a county bootstrap would overstate certainty |
| Train 2010, 2014, 2018 | Train 2014, 2018 (2010 sensitivity only) | ACS release timing rule: no compliant release before the 2010 election |
| News sentiment (GDELT), BLS unemployment | Dropped; Experiment 3 = feature-group ablation | Not reachable / not reliable in the time available |
| Senate and governor races | Senate only | County governor history was not available in the open sources we used |
| Score on unofficial results, then re-score on certified results | Unofficial snapshot only (Pushbuild, Nov 6) | The pinned open source has not published certified files; counties still counting are flagged and tested (−12% when excluded) |
| Tag the model in git before any 2026 results enter the repo | The 2026 raw files were in the freeze commit; no selection code reads them | The freeze is evidenced by GitHub push times (freeze 17:53:54 UTC, test script 18:05:55 UTC on Dec 2) |

**B2's definition.** B2's rule (swing against the president's party) was written down on Dec 2, before the freeze.
The rule comes from political-science convention (Campbell 1960; Tufte 1975) and its size (5.6 margin points) was
estimated only from training years. The verdict does not depend on it: the model also fails against Ridge-level error,
and against B2 the gap holds in 11 of 12 leave-one-state-out runs.

**Event threshold.** Watchlist ranking uses the training years' top-10% swing (20.1 pts) because the 2026 threshold
(23.5 pts) is unknown on Oct 27; scoring uses the 2026 top-10% definition fixed in the proposal.

## Grid-edge sensitivity (step 8)
Every tuned model chose an edge of its grid. Extending the grids on the 2022 backtest gives Ridge alpha 1000 and
Lasso 0.003 (now interior), GAM lam 600, LightGBM 150 trees / 7 leaves / 400 per leaf (MAE 5.00; trees and leaf
size now interior, leaves still at the upper edge). LightGBM still beats the best linear model by 15.4%, so the
linear-vs-nonlinear choice does not hinge on the grid edges; the exact LightGBM optimum is not pinned down.

## Selection stability (step 9)
Leave-one-midterm-out selection with the same rules: validating on 2014 selects Ridge (LightGBM 4% worse); on 2018
LightGBM wins the rule against Ridge but B2 is best overall (12.4 vs 14.7); only on 2022 does LightGBM win outright.
The 2022 gain over Ridge (8.9%) has a state-clustered 95% CI of −3% to +20%. The selection was therefore fragile,
consistent with the 2026 rejection. Cause: the president's-party sign is +1 in only one training year (2018), so
the models never see the "swing against a Republican president" pattern more than once; B2 builds that symmetry in.

## Watchlist misses (2026)
The frozen model's 8 misses are all in CO (4, three still counting in the snapshot), MN (3) and AR (1). Six of the
eight had a 2024 Democratic share of 41-47%; the county forecasts were too Democratic (MN's state level +8.5; the
CO and AR misses were county-level).

## Independent audit findings and responses
| Finding | Response |
|---|---|
| GA 2022 and LA 2014 targets are December runoffs | Kept in the frozen result (pre-registered); step 7 repeats everything with GA 2022 November general (MEDSL) and LA 2014 dropped |
| ME 2018 (independent won) and FL 2010 treated as D-vs-R | Step 7 drops state-years with > 30% third-party vote. Verdict unchanged: REJECT (−13.8%, P@50 0.80 vs 0.96) |
| 'Statewide result known' used unweighted county means (optimistic) | Replaced by a vote-weighted statewide shift: B2 4.77, model 5.99 (was 4.13 / 5.11); conclusion unchanged |
| Windows `autocrlf` breaks raw-file checksums | `.gitattributes` marks data and outputs as binary |
| numpy 2.5.3 needs Python 3.12 | Docs now say 3.12+ |
| Watchlist scoring uses the training swing threshold (20.1 pts) while the 2026 event uses the 2026 top-10% threshold (23.5) | By design: the test-year threshold is unknown at the decision moment |
| Ablation code uses `elif` (would drop only one group if both qualified) | Not triggered in the frozen run; step 7 applies the rule to both groups |
| `cv_mae_swing_pp` is in share points (×100), not margin points | Noted; only used for hyper-parameter choice |
| Selected precision@50 varies 0.76-0.84 across seeds (0.80 on corrected data) | Always below B2's 0.96; reported as fragile |

## Extended model comparison (Dec 6)
* **Why.** The selection analysis (step 9) showed a structural problem: one training year with a Republican
  president. The team extended the comparison to a president-aligned representation and further model families
  (support vector machines, clustering, neural networks), and shortened the limitations list.
* **Rules** (`docs/PREREGISTRATION_v2.md`, pushed `62e8c1e` before the selection was committed): president-aligned representation, six
  candidates, leave-one-midterm-out selection with a 5% bar and a 2-of-3-years rule.
* **Selection** (step 10, pushed `e985473` before the 2026 script): SVR best at 9.32 vs B2 9.60 (+2.9%, better in
  2014 and 2022, worse in 2018). Below the bar, so the simple rule stands. Feature-group ablation is not run when no
  model is selected.
* **2026** (step 11): the selection returned B2, so the main verdict stands. Exploratory candidate scores are
  reported, not used.
* **Real-poll test** (step 11): anchoring B2 to PollCheck's final poll averages gives MAE 5.23 vs 10.60 (gain 51%,
  CI 43-58%), P@50 0.98 vs 0.96: the recommended configuration passes all three rejection rules on real data.
  Caveats: the averages are from the eve of the election, six days after the decision moment; Virginia is a site
  estimate (without it: 5.14 vs 10.68); the 80% anchored interval covered 70%.
* **Deviation from the written rules.** They said Virginia, which has only a site estimate, would be reported
  separately. The headline includes it, with the result for the 11 states with a real poll average reported alongside.
* **Timing.** The extension was run after the main test, so its 2026 scores are exploratory; the frozen LightGBM
  stays the primary result.

## Integrity notes
* The 2026 raw file was in the repository before the freeze. No 2026 county result was read by any model-selection code: `02_backtest_2022.py` builds
  the panel with `include_2026=False`, and the only post-freeze code change (making model factories picklable)
  reproduces the backtest table byte-for-byte on the compared columns.
* Git tags cannot be pushed from our AI build environment; the immutable release `v1.0-final` is created by a
  team member in the GitHub web interface (Releases → Draft a new release) on the final commit, after the member
  sign-offs are committed.
