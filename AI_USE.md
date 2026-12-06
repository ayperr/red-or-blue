# AI-use record

**Tool:** Claude (Anthropic), Opus 5.5, used through the Claude app with a cloud workspace connected to this
repository, Nov 11, Dec 2 and Dec 6, 2026. **Operator:** Ayper Seyyedbaily, with Emile Moyson and Randall Brown
reviewing outputs.

**Division of work.** The ideas and decisions in this project are ours: the topic and research question, the
stakeholder and the decision, the evaluation contract and rejection rules, the choice of the 2026 midterms as the
test, the choice to explore the models taught in class (regularised regression, GAMs and boosting in version 1;
support vector machines, clustering and neural networks in version 2), the data we used, every business decision
and the final recommendation. Claude was our implementation and writing assistant. It wrote and ran the code that
carried out our design (ingestion, features, models, evaluation, figures, demo and tests) and drafted and edited
text for the proposal, documentation, report and slides from our answers, notes and instructions. We reviewed every
output, directed the revisions, dropped suggestions that did not hold up (item 6 below) and are responsible for
every submitted claim.

## Material prompts and what was used
Prompts are quoted as typed (typos kept), with the AI output that was used.

| # | Date | Prompt (team's words) | AI output | Used? |
|---|---|---|---|---|
| 1 | Nov 11 | "Help me make this for" + the Step 5 instructions and our six interest-card answers (title, data, feasibility risk, skills, working style, team) | Two-page proposal + team contract | Yes, after team edits |
| 2 | Nov 11 | "i mean the 2026 midterms will have their results by next week too and far more interesting and recent to check. cuz the results are unexpected too so lots of errors then" (written 8 days after Election Day, while counting continued) | Evaluation re-framed: 2026 as the primary sealed test, 2022 for selection only | Yes |
| 3 | Nov 11 | "tres is randall brown and emile is emile moyson"; "but make it a simple looking pdf document"; the Week 1-8 lecture PDFs with "these are slides until now" | Names filled in; plain PDF; proposal aligned to the course's seven proposal blocks and red flags | Yes |
| 4 | Dec 2 | Final-submission instructions, the rubric screenshots and "Let's make the final submission for this project. make it super good and good for the rubric" | Plan; asked what already existed | Yes |
| 5 | Dec 2 | "where can i download them? give me link"; "i got a census api key" | Data links; `scripts/00_pull_acs.py` with the release-timing rule | Yes; script run by Ayper locally |
| 6 | Dec 2 | "i downloaded the 3 files and made a github repo … what else do you need?" | Found open GitHub sources (Heideman, Pushbuild); built the pipeline | Yes |
| 7 | Dec 2 | "Randall has done the front end of the project, thinking about how to visualize, write and present it. Emile and I have done the back end together: the analysis, which models, etc." | Contribution statements | Yes, pending member confirmation |
| 8 | Dec 2 | "now make everything … make sure we get full points from the rubric and everything is done. also make the presentation for after" | Experiments, 2026 test, robustness, figures, demo, tests, docs, PDF, slides | Yes, after verification below |
| 9 | Dec 2 | "run an independent code checker and then an independent reviewer and then the independent grader" | Three separate Claude agents, each told to work only from the repository, PDF and slides, not to edit files, and to verify every finding by running code; their findings and our responses are in `docs/DECISIONS.md` and below | Yes |
| 10 | Dec 3 | "remind me sunday to send you all slides of the course so we can change the project a bit and maybe find a strong enough model to not reject and also to try to reduce the limitations list. also to make everything in latex" | Reminder; plan for a disclosed version 2 | Yes |
| 11 | Dec 6 | The Week 1-12 lecture slides and exercises 1-4 with "now you can rebuild everything. lets see if w eget a better result with all the theory." | `docs/PREREGISTRATION_v2.md` (pushed before fitting), v2 candidates (`src/redorblue/v2.py`), steps 10-12, the real-poll anchored test, the LaTeX package (`report/`) | Yes; selection rule applied as written, v2 = B2 |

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
| Independent AI code audit | A separate Claude agent with no access to our reasoning re-read all code, re-ran the pipeline in a copy and recomputed key numbers (findings in `docs/DECISIONS.md`) | No leakage; all outputs reproduced; 5 major findings fixed or tested (verdict unchanged) |
| Independent AI content review | Another separate Claude agent checked 45+ numbers in the PDF and slides against `outputs/`, cross-document consistency and requirement coverage | 6 high, 15 medium findings; fixes in items 12-16 below |
| v2 not tuned on 2026 | Pre-registration pushed (`62e8c1e`) before any v2 fit; selection result pushed (`e985473`) before the 2026 script; `test_v2_selection_never_loaded_2026` checks the selection reads only the 2010-2022 panel and applies the rule | Pass; best candidate missed the bar, v2 = B2 |
| v2 representation | `test_v2_representation_round_trip`: the president-aligned target maps back to the exact share | Pass |
| Poll file | Transcribed by hand from the PollCheck page; SHA-256 in `data/checksums.json`; state statewide shares recomputed from county results for the poll-error table | Pass; Virginia flagged as a site estimate |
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
7. **Tag push blocked.** The AI environment cannot push git tags; a team member creates `v1.0-final` in GitHub on the final commit.
8. **Figure label overlaps** in two charts fixed after visual inspection.
9. **Missed by our own cross-check, caught by the audit:** our MEDSL check showed a 0.75-pt gap in Georgia that we
   did not follow up; it was the December runoff. With ME 2018 and LA 2014 it is corrected in step 7.
10. **Optimistic diagnostic:** the first 'statewide result known' analysis removed unweighted county means;
   replaced by a vote-weighted statewide shift (4.8 vs 6.0 instead of 4.1 vs 5.1).
11. **Windows reproducibility:** line-ending conversion would have broken the checksums; fixed with `.gitattributes`.
12. **Dating of the rules:** our first write-up called the Nov 11 rules "pre-registered before any 2026 numbers";
   they were written after Election Day, and the ablation rule and B2 definition were added on Dec 2 (before the freeze).
   Corrected everywhere.
13. **Recommendation not implemented:** "swing rule + statewide estimate" is now a demo option
   (`--state-estimates`) and was tested with simulated polling error (post-hoc P3).
14. **A factual slip:** a slide said B2 had the lowest 2026 error; Ridge did (10.41 vs 10.60). Corrected.
15. **Overstated interpretations:** "statewide shock no county model could see", the education-pattern claim and
   "survives every robustness check" were narrowed to what the evidence shows.
16. **Responsible use:** added "not for publication", a coverage-equity limitation, and a neutral (non-party)
   colour scale for the error map.
17. **Process deviation:** the team contract planned pull-request review with no direct commits to `main`;
   all commits were made directly to `main` on Dec 2 by the AI-assisted workflow. Review happened after the
   fact (the three independent AI checks and the member sign-off below), not through pull requests.

18. **Temptation to cherry-pick (avoided).** In the exploratory 2026 scores, ridge (ranked fourth in selection) had the
   lowest 2026 error (8.93 vs 10.60) and k-means county types were marginally best when anchored (5.19 vs 5.23).
   Promoting either after seeing 2026 would be tuning on the test; both are reported as exploratory only.
19. **Anchored intervals too narrow.** The real-poll test showed the anchored 80% interval covered 70%, because it
   ignores polling error (the 2026 polls under-stated Democrats by 4.8 pts). Disclosed; not recalibrated on 2026.

## Consequential human decisions
All decisions that shaped the project were made by the team:
* The topic, the research question, the stakeholder (an election desk) and the decision it supports (a 50-county
  watchlist seven days before Election Day), and the rejection rules (team, Nov 11).
* Making the 2026 midterms the sealed test, so the system is judged on the newest and least predictable election (Ayper).
* Which models to explore: the methods taught in class, from regularised regression and GAMs to boosting in
  version 1, and support vector machines, clustering and neural networks in version 2 (Ayper and Emile).
* The data: downloading the MIT files, obtaining the Census key and running the ACS script, and approving the
  sources and the scope changes (team, Dec 2).
* Accepting the rejection rather than tuning on 2026 results, and what to recommend to the desk (team).
* Running version 2 to test whether the rest of the course could beat the simple rule, with its rules written down
  before any model was fitted, and keeping version 1 as the primary result (team, Dec 6).
* Shortening the limitations, moving the package to LaTeX in our own paper style, and the visual and narrative
  design of the figures, demo and presentation (Randall for the front end, the team for the report).
* What to claim in the report and presentation (team).

## Team verification sign-off (each member completes before submission)
| Member | Date | Machine / OS / Python | What I personally checked or changed | Result | Initials |
|---|---|---|---|---|---|
| Ayper Seyyedbaily | | | Fresh clone at `v1.0-final`, `python run_all.py`; headline numbers vs PDF | | |
| Emile Moyson | | | Fresh clone on a second machine; read `models.py`, `metrics.py`, `evaluate.py` | | |
| Randall Brown | | | Figures, demo map and slides vs `outputs/tables/` | | |

Each member also confirms they can explain: the data-timing rule, the evaluation contract, why the model was
rejected, and the main failure case.
