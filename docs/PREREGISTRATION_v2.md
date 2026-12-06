# Version 2 pre-registration (written Dec 6, 2026, before any v2 model is fitted)

## Why a version 2
Version 1 (LightGBM, frozen Dec 2, commit `5bee92b`) was rejected on 2026. Its diagnosis (steps 3-9) showed a
structural flaw: the model sees "which party holds the White House" only as a sign feature that is +1 in a single
training year (2018), so it cannot learn the midterm swing against the president's party, which B2 builds in.
Version 2 applies what the course taught after Week 8 (SVMs, clustering with silhouette and stability evidence,
neural networks with generalization controls) to fix that flaw.

**Disclosure.** v2 is designed after seeing v1's 2026 failure analysis, which includes the size and direction of
the 2026 wave. No 2026 county result is used to fit, tune or select v2, but the 2026 score of v2 is therefore not a
fully blind test. The package reports v1 (frozen, rejected) as the primary pre-registered result and v2 as a
disclosed second iteration. A truly blind test of v2 is the 2030 midterm (or the 2028 Senate races).

## Representation (fixed before fitting)
Every county is described from the **president's party's** point of view, so that all training midterms teach the
same pattern:
- aligned share `a = 0.5 - sign * (share - 0.5)`: the president's party's two-party share (sign = +1 for a
  Republican president, -1 for a Democratic one);
- target: aligned swing `t = a - a_prev`, where `a_prev` is the aligned share in the presidential election E-2;
- aligned partisanship features: `pres_prev_aligned`, `state_pres_prev_aligned`, and the aligned two-party share of
  the state's previous regular race for the same Senate seat (E-6; the 2026 specials in FL and OH use 2022);
- non-partisan features: `log_pres_votes` and the ten ACS features (release E-2), unchanged from v1.
No feature uses the sign directly, so no model can depend on how many training years had each party in power.
Forecast: `share_hat = pres_prev - sign * t_hat`.

## Candidates (all predict t; all fitted only on training years)
| ID | Model | Course week |
|---|---|---|
| B2 | constant aligned swing = mean of training t (identical to v1's B2) | baseline |
| V2-R | B2 + ridge regression on the deviation from that mean (alpha by grouped CV; large alpha = B2) | 4-5 |
| V2-K | B2 + shrunken k-means county-type effects (K by silhouette and resampling stability; shrinkage by CV) | 9-11 |
| V2-S | support vector regression, RBF kernel (C, epsilon by grouped CV) | 8-9 |
| V2-G | LightGBM on the aligned representation (v1 grid) | 6-7 |
| V2-N | small neural network (MLP, early stopping, weight decay) | 12 |

Hyper-parameters are chosen inside the training years by 5-fold cross-validation grouped by state.

## Selection rule (2026 never loaded)
1. Leave-one-midterm-out over 2014, 2018 and 2022: each year is held out in turn and the candidate is trained on
   the other two. Score: margin MAE (primary) and precision@50 (decision metric), as in the v1 contract.
2. The selected v2 system is the candidate with the lowest mean held-out MAE, **if** it beats B2's mean held-out MAE
   by at least 5% **and** beats B2 in at least two of the three held-out years. Otherwise v2 = B2 (no model).
3. Feature groups (seat history, ACS) are kept only if removing them raises the selected candidate's mean held-out MAE.
4. The selection result is committed and pushed before the 2026 test script for v2 runs.

## 2026 test (unchanged contract)
Refit the selected v2 on 2014, 2018 and 2022 and score once on the same 1,236 counties with the v1 rules: reject if
the MAE gain over B2 is under 10%, if precision@50 does not beat B2, or if the state-clustered 95% CI of the gain
includes zero. Report the result whatever it is.

## Additional test of the recommended configuration (new, real data)
Anchor each system to the **final pre-election polling average** of each state (PollCheck, retrieved Dec 5, 2026;
`data/raw/polls/`), not to the true result, and score county MAE and precision@50. These averages are from the eve
of the election, six days after our Oct 27 decision moment; Virginia has no poll average (PollCheck shows an
estimate) and is reported separately.
