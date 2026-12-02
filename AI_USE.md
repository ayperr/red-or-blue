# AI-use record

**Tool:** Claude (Anthropic), Opus 5.5, used through the Claude app with a cloud workspace connected to this
repository, Nov 11 and Dec 2, 2026. **Operator:** Ayper Seyyedbaily, with Emile Moyson and Randall Brown
reviewing outputs.
**Scope of use (material):** the AI drafted the proposal text, wrote most of the code in this repository
(ingestion, features, models, evaluation, figures, demo, tests), ran the pipeline in its workspace, and
drafted the README, data, model-card and decision documents and the final PDF and slides. The team set the
problem, stakeholder, decision and evaluation contract, supplied data and the Census key, made the scope
decisions below, and is responsible for every submitted claim.

## Material prompts and what was used
| # | Prompt (team's words, abridged) | AI output | Used? |
|---|---|---|---|
| 1 | "Help me make this" (Step 5 proposal from our team answers) | Two-page proposal + team contract | Yes, after team edits (names, roles) |
| 2 | "The 2026 midterms will have their results by next week… far more interesting" | Re-framed evaluation: 2026 as the primary sealed test, 2022 for selection only | Yes |
| 3 | "Use the slides" (Weeks 1-8 lecture PDFs) | Aligned the proposal to the course's seven proposal blocks and red flags | Yes |
| 4 | "Where can I download them? give me link" | Links to MEDSL, Census, BLS, GDELT, state offices | Partly (MEDSL, Census used) |
| 5 | "I got a census API key" | `scripts/00_pull_acs.py` with the release-timing (leakage) rule | Yes; run by Ayper locally |
| 6 | "Make everything… full points… and the presentation" | Full pipeline, experiments, tests, docs, PDF, slides | Yes, after verification below |

## Verification performed
| Claim or component | How it was verified | Result |
|---|---|---|
| Raw data integrity | SHA-256 of every raw file stored in `data/checksums.json`; checked in step 1 and in `pytest`. Heideman hash matches the publisher's own `SHA256SUMS.txt` | Pass |
| Heideman Senate shares are correct | Independent comparison with MEDSL 2022 county file (`audit_medsl_crosscheck_2022.csv`) | Mean abs diff 0.075 pts after fixing a MEDSL coding issue; the remaining GA gap was a runoff (item 9) |
| 2026 county matching | Name→FIPS match report per state (`audit_2026_county_match.csv`); test asserts 100% | 1,236/1,236 |
| No target leakage | `test_no_target_leakage`: `pres_prev` equals the E−2 presidential share; ACS year ≤ E−2; target columns absent from features | Pass |
| ACS script | Run against a mocked API before Ayper ran it; output sanity check (3,220-3,222 counties per release, 0.01% missing income) | Pass |
| Model frozen before test | Commit `5bee92b` pushed before `03_test_2026.py` existed in the repository; `test_model_frozen_before_test` | Pass |
| Post-freeze refactor changed nothing | Re-ran the backtest after the pickling fix; compared output table (diff empty) | Pass |
| Reported numbers reproduce | `test_reported_numbers_reproduce` recomputes the headline MAE from the predictions file; full `run_all.py` from a fresh clone | Pass (see PDF, reproduction check) |
| Statistical claims | State-clustered bootstrap (2,000 resamples) instead of county-level resampling, because errors within a state are correlated | Reported with CIs |
| Figures | Each figure rendered and inspected; labels checked against tables | Two overlap fixes |
| Independent code audit | A separate AI agent with no access to our reasoning re-read all code, re-ran the pipeline in a copy and recomputed key numbers (findings in `docs/DECISIONS.md`) | No leakage; all outputs reproduced; 5 major issues fixed or tested (verdict unchanged) |
| Library methods | LightGBM, scikit-learn, pyGAM parameters checked against their documentation (L1 objective, GroupKFold, LinearGAM terms) | Pass |

## Failures and corrections
1. **MEDSL party labels.** The first cross-check showed 51-pt and 35-pt differences in MD and IL. Inspection
   showed MEDSL codes the Democratic nominee's `party_simplified` as OTHER there; the check now uses
   `party_detailed`. Our model data (Heideman) were never affected.
2. **API key placement.** The first local run of the ACS script failed because the key was pasted into
   `os.environ.get(...)` as a variable name; fixed by setting `CENSUS_API_KEY` in the terminal. The key is
   not in the repository.
3. **Pickling error** when saving the final model (nested factory functions). Moved factories to module
   level; verified the backtest is unchanged (above).
4. **Assumption corrected by evidence.** The proposal called B2 "the stronger baseline"; in 2022 it was the
   weakest (7.04 vs 5.92 for B1). We kept B2 as the pre-registered comparator and also report B1.
5. **Scope.** GDELT, BLS and generic-ballot inputs were dropped (reasons in `docs/DECISIONS.md`).
6. **Hypothesis rejected.** The AI suggested nominal-income drift as the cause of the 2026 failure; the
   post-hoc test (income percentile rank) did not improve error, so the claim was not made.
7. **Tag push blocked.** The AI environment cannot push git tags; the team created `v1.0-final` in GitHub.
8. **Figure label overlaps** in two charts fixed after visual inspection.
9. **Missed by our own cross-check, caught by the audit:** our MEDSL check showed a 0.75-pt gap in Georgia that we
   did not follow up; it was the December runoff. With ME 2018 and LA 2014 it is corrected in step 7.
10. **Optimistic diagnostic:** the first 'statewide result known' analysis removed unweighted county means;
   replaced by a vote-weighted statewide shift (4.8 vs 6.0 instead of 4.1 vs 5.1).
11. **Windows reproducibility:** line-ending conversion would have broken the checksums; fixed with `.gitattributes`.

## Consequential human decisions
* Topic, stakeholder (election desk), decision (50-county watchlist, 7 days out) and the rejection rules
  (team, Nov 11).
* Making the 2026 midterms the primary test (Ayper).
* Choosing data sources and approving the scope changes (team, Dec 2).
* Accepting the rejection rather than tuning on 2026 results, and recommending B2 to the stakeholder (team).
* What to claim in the report and presentation (team).

## Team verification sign-off (complete before submission)
- [ ] Ayper: fresh clone at `v1.0-final`, `python run_all.py` passes, headline numbers match the PDF
- [ ] Emile: fresh clone reproduction on a second machine; reviewed `models.py`, `metrics.py`, `evaluate.py`
- [ ] Randall: reviewed figures, demo map and slides against `outputs/tables/`
- [ ] All: each member can explain the data timing rule, the evaluation contract, why the model was rejected
  and the main failure case
