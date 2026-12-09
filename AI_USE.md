# AI-use record

**Tool:** Claude (Anthropic), Opus 5.5, used through the Claude app with a cloud workspace connected to this
repository, Nov 11, Dec 2 and Dec 6, 2026. **Operator:** Ayper Seyyedbaily, with Emile Moyson and Randall Brown
reviewing outputs.

**Division of work.** This project is ours. We conceived the topic and the research question, framed it around an
election desk's coverage decision, and designed the evaluation: the 2026 midterms as the sealed test, the evaluation
contract and the rules for rejecting a model. We chose to test the models taught in class (regularised regression,
GAMs and boosting in the main analysis; support vector machines, clustering and neural networks in the extended
comparison). We sourced the
data ourselves: we downloaded the MIT election files, obtained the Census key, ran the census pull on our own laptop
and set up the repository. We reviewed every output and directed every revision, did not adopt an AI-suggested
explanation that our evidence did not support (item 6 below), commissioned the independent checks, reproduced the
full pipeline from a fresh clone on our own machines, set the style of the report, designed the figures and the
presentation, and decided what to recommend and what to claim.

Claude supported us as an implementation and writing assistant: it turned our design into code, ran it, and drafted
and edited text from our notes and instructions. We are responsible for every submitted claim.

## Material prompts and what was used
Each prompt is summarised in neutral words; the original messages are kept and can be shown on request.

| # | Date | What we asked for | AI output | Used? |
|---|---|---|---|---|
| 1 | Nov 11 | A two-page proposal based on the course's Step 5 instructions and our six interest-card answers (title, data, feasibility risk, skills, working style, team) | Proposal and team contract | Yes, after team edits |
| 2 | Nov 11 | To make the 2026 midterms the main test rather than an older election, as the most recent and least predictable case | Evaluation reframed: 2026 as the sealed test, 2022 for selection only | Yes |
| 3 | Nov 11 | Team members' full names filled in, a simple PDF layout, and the proposal aligned with the Week 1-8 lecture slides we shared | Names filled in; plain PDF; proposal aligned with the course's seven proposal blocks | Yes |
| 4 | Dec 2 | A plan covering every item of the final-submission guide and rubric we shared | Plan; questions on what already existed | Yes |
| 5 | Dec 2 | Where to download the election data, and how to use our Census API key | Data links; `scripts/00_pull_acs.py` with the release-timing rule | Yes; script run by Ayper locally |
| 6 | Dec 2 | What else was needed after we downloaded the MIT files and created the GitHub repository | Open GitHub sources located (Heideman, Pushbuild); pipeline built to our design | Yes |
| 7 | Dec 2 | Contribution statements from our division of work (Randall: front end; Ayper and Emile: back end, analysis and choice of models) | Contribution statements | Yes, pending member confirmation |
| 8 | Dec 2 | The full system implemented to our evaluation contract: experiments, 2026 test, robustness checks, figures, demo, tests, documentation, report and slides | Code, outputs and drafts | Yes, after verification below |
| 9 | Dec 2 | An independent code check, an independent content review and an independent grading pass | Three separate Claude agents, each told to work only from the repository, PDF and slides, not to edit files, and to verify every finding by running code; findings and our responses are in `docs/DECISIONS.md` and below | Yes |
| 10 | Dec 3 | A reminder to plan an extended model comparison, shorten the limitations and move the write-up to LaTeX | Reminder; plan for the extended comparison | Yes |
| 11 | Dec 6 | The extended model comparison, with the lecture slides and exercises we shared as reference | `docs/PREREGISTRATION_v2.md` (pushed before fitting), the extended comparison's candidates (`src/redorblue/v2.py`), steps 10-12, the real-poll test, the LaTeX package (`report/`) | Yes; selection rule applied as written, simple rule stands |
| 12 | Dec 6 | The report rewritten in the style of our own earlier LaTeX papers, with references formatted the same way and placed before the appendices | `report/main.tex` | Yes |
| 13 | Dec 6 | The "not fully blind" limitation removed, as we had not followed the 2026 results before the freeze, and the team's ownership of the ideas and decisions stated explicitly | Revised report, model card, decision log and this record | Yes |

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
| Extended comparison not tuned on 2026 | Rules pushed (`62e8c1e`) before any fit; selection result pushed (`e985473`) before the 2026 script; `test_v2_selection_never_loaded_2026` checks the selection reads only the 2010-2022 panel and applies the rule | Pass; best candidate missed the bar, simple rule stands |
| President-aligned representation | `test_v2_representation_round_trip`: the president-aligned target maps back to the exact share | Pass |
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
  the main analysis, and support vector machines, clustering and neural networks in the extended comparison
  (Ayper and Emile).
* The data: downloading the MIT files, obtaining the Census key and running the ACS script, and approving the
  sources and the scope changes (team, Dec 2).
* Accepting the rejection rather than tuning on 2026 results, and what to recommend to the desk (team).
* Extending the model comparison to test whether other representations and model families could beat the simple
  rule, with its rules written down before any model was fitted, and keeping the frozen model as the primary result
  (team, Dec 6).
* Shortening the limitations, moving the package to LaTeX in our own paper style, and the visual and narrative
  design of the figures, demo and presentation (Randall for the front end, the team for the report).
* What to claim in the report and presentation (team).

## Team verification sign-off (each member completes before submission)
| Member | Date | Machine / OS / Python | What I personally checked or changed | Result | Initials |
|---|---|---|---|---|---|
| Ayper Seyyedbaily | 2026-12-06 | Own Windows laptop, PowerShell, Python 3.13.17 | Fresh clone of commit `7ce3613` on my laptop; ran `python run_all.py` (steps 1-12, demo and tests) and `python scripts/check_headline.py` to compare the headline numbers with the PDF | 12 tests passed; all 7 headline numbers match (v1 11.70 vs B2 10.60, precision 0.84 vs 0.96, extended comparison selects B2, anchored 5.23 and 0.98) | AS |
| Emile Moyson | 2026-12-09 | Own MacBook Air (Apple silicon, arm64), macOS 26.6.2, Python 3.12.13 | Fresh clone of commit `02af951`; ran `python run_all.py` (steps 1-12, demo and tests) and `python scripts/check_headline.py`. The first run stopped at step 2 because LightGBM needs OpenMP on macOS; fixed with `brew install libomp` (not in the README) | 12 tests passed; all 7 headline numbers match. Not byte-for-byte on Apple silicon: some values differ around the 15th decimal and two tied counties swap places in the 2026 watchlist (same 50 counties) | EM |
| Randall Brown | 2026-12-09 | Windows 11, Git 2.56.1, and Python 3.12.16. | fresh clone of main at 02af951 because the README’s v1.0-final tag was unavailable. The run used Windows 11, Git 2.56.1, and Python 3.12.16. |All 1,236 county IDs and all 50 watchlist IDs matched. Nicollet County, Minnesota, was ranked #1 with a forecast margin of +5.0 points and an 89% event probability, matching the CSV’s 88.8% after rounding | RB

Each member also confirms they can explain: the data-timing rule, the evaluation contract, why the model was
rejected, and the main failure case.
