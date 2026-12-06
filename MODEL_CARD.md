# System card: Red or Blue? county watchlist

## Intended use
* **User:** a newsroom election-desk editor (secondary: political analysts).
* **Decision:** which 50 counties to cover (reporters, local polling, election-night attention),
  chosen 7 days before a midterm Election Day.
* **Output:** per county, forecast Democratic two-party share in the Senate race, 80% interval,
  probability of a flip or top-10% swing, watchlist rank and caution flags.
* **Recommended configuration:** each county's last presidential result shifted so every state matches the desk's
  final statewide polling average (`--state-estimates`; anchored, B2 and persistence are identical). Tested on 2026
  with real final poll averages: county MAE 5.23 vs 10.60 unanchored (gain 51%, CI 43-58%), precision@50 0.98 vs 0.96;
  passes all three rejection rules. The LightGBM (v1) and the v2 course models are advisory only.

## Not for
* Predicting or profiling individual voters; targeting persuasion, turnout or suppression at any
  demographic group. Demographic features are used only as county aggregates to forecast county totals.
* Calling races, predicting who wins a state, or any statement about who should win.
* Counties under 2,000 presidential votes or with features outside the training range (the demo prints a
  `use_caution` flag), and results still being counted (flagged in the evaluation predictions file): treat
  forecasts there as unreliable.
* Elections other than U.S. Senate midterms (House, governor, presidential years, primaries) without a new
  validation. The 2026 test included two special Senate elections (FL, OH); excluding them makes the model's
  result worse (−13%), not better.
* Publication: output is for internal coverage planning; do not publish county forecasts, which could
  influence turnout.

## Evidence summary
| | 2022 backtest | 2026 sealed test |
|---|---|---|
| Selected LightGBM, margin MAE | 5.03 | 11.70 |
| B2 uniform midterm swing | 7.04 | 10.60 |
| Precision@50 (selected / B2) | 0.48 / 0.34 | 0.84 / 0.96 |
| 80% interval coverage (selected) | 1.00 (too wide) | 0.74 |

Rejected on 2026 by all three pre-registered rules. Repeating selection and test on audit-corrected data
(runoffs and non-D-vs-R contests fixed) gives the same model and the same verdict: 11.75 vs 10.32, P@50 0.80 vs 0.96. Robust to removing any one state except Texas
(+6%, still below the 10% bar), to seeds, training windows, vote weighting, excluding special elections,
small counties and counties still counting.

## Version 2 (disclosed second iteration, Dec 6)
Six candidates on a president's-party representation (ridge, k-means county types, SVR, LightGBM, MLP, and B2),
selected by leave-one-midterm-out with 2026 never loaded: best SVR, 2.9% better than B2, below the 5% bar, so v2 = B2.
v2 was designed after seeing v1's 2026 failure, so its 2026 numbers are not a blind test.

## Known failure modes
1. **Wave size.** The 2026 average county swing (+15.7 margin points toward Democrats) exceeded every
   training-year average (largest: +12.1 in 2018). The state-level part accounts for 76% of the selected
   model's squared error (B2 77%, B1 88%).
2. **State-level overfitting.** The model's most-used feature is the statewide presidential share (42% of tree
   splits). Its state-level misses varied far more than B2's (SD across states 8.7 vs 5.0 pts: TX −21.6,
   SC −21.1, LA −17.4; MN +8.5), consistent with state patterns from ~90 training state-elections not carrying over.
3. **Wrong county pattern.** It predicted larger swings in college-educated counties (+7.1 vs +3.6); the 2026
   swing was slightly larger in the least-educated third (+17.0 vs +14.9), as in 2018. The ~10-pt level miss
   dwarfs this gradient. Within-state rank correlation of predicted vs
   actual swing: median 0.04. Even with the true statewide result supplied (each state shifted so its vote-weighted forecast is exact), its
   county error (6.0) is worse than a uniform shift (4.8). With a realistic statewide estimate (simulated
   polling error SD 4 margin pts, counties weighted by 2024 votes), B2 anchored scores MAE 6.3 and precision@50
   0.96; the model anchored 7.3 and 0.74 (post-hoc P3).
4. **Interval calibration varies by year.** 80% intervals covered 97-100% in 2022 (too wide) and 74% in 2026.

## Limitations
**Anchored mode:** the 80% interval and event probability use within-state leave-one-year-out errors (statewide level
removed), so they assume the statewide estimate is right. With real 2026 polls, which under-stated Democrats by 4.8 pts
on average, the interval covered 70% of counties instead of 80%; the desk should widen it by its own view of polling error.

**Coverage equity:** ranking by flip probability steers reporters away from safe, small and
minority-majority counties; desks should reserve coverage for them on other grounds.

Twelve 2026 test states (those with machine-readable county feeds); unofficial counts; four training
midterms; no candidate or campaign-finance inputs; polls tested in one cycle only and from the eve of the election
(six days after the decision moment); Alaska and Hawaii excluded;
the 2026 statewide outcomes were public before the model was frozen (the team saw headlines), although no
2026 county result was used in any choice (see `docs/DECISIONS.md`).
