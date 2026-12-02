# System card: Red or Blue? county watchlist

## Intended use
* **User:** a newsroom election-desk editor (secondary: political analysts).
* **Decision:** which 50 counties to cover (reporters, local polling, election-night attention),
  chosen 7 days before a midterm Election Day.
* **Output:** per county, forecast Democratic two-party share in the Senate race, 80% interval,
  probability of a flip or top-10% swing, watchlist rank and caution flags.
* **Recommended configuration (after the 2026 test):** `--method b2` ranking, combined with the desk's own
  statewide polling estimate for the level. The LightGBM forecast is advisory only.

## Not for
* Predicting or profiling individual voters; targeting persuasion, turnout or suppression at any
  demographic group. Demographic features are used only as county aggregates to forecast county totals.
* Calling races, predicting who wins a state, or any statement about who should win.
* Counties under 2,000 presidential votes or with features outside the training range (the demo prints a
  `use_caution` flag), and results still being counted (flagged in the evaluation predictions file): treat
  forecasts there as unreliable.
* Elections other than regular U.S. Senate midterms (House, governor, presidential years, primaries,
  specials) without a new validation.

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

## Known failure modes
1. **Wave size.** All systems under-forecast the 2026 Democratic swing (actual mean +15.7 pts of margin vs
   training mean absolute swing 9.5). 76% of the selected model's squared error is a statewide shock.
2. **State-level overfitting.** The model's most-used feature is the statewide presidential share; with
   only ~90 training state-elections it learned state-level swing quirks that reversed in 2026 (TX −21.6,
   SC −21.1, LA −17.4 pts bias; MN +8.5).
3. **Wrong county pattern.** It expected larger swings in college-educated counties; the 2026 swing was
   largest in the least-educated third (+17.0 vs +14.9). Within-state rank correlation of predicted vs
   actual swing: median 0.04. Even with the true statewide result supplied (each state shifted so its vote-weighted forecast is exact), its
   county error (6.0) is worse than a uniform shift (4.8).
4. **Interval calibration varies by year.** 80% intervals covered 97-100% in 2022 (too wide) and 74% in 2026.

## Limitations
Twelve 2026 test states (those with machine-readable county feeds); unofficial counts; four training
midterms; nominal income; no polling, candidate or campaign-finance inputs; Alaska and Hawaii excluded;
the 2026 statewide outcomes were public before the model was frozen (the team saw headlines), although no
2026 county result was used in any choice (see `docs/DECISIONS.md`).
