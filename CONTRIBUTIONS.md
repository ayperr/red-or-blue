# Individual contribution statements

Each member reviews and confirms their own statement before submission. AI assistance is recorded in
`AI_USE.md`; every member is responsible for understanding and defending the whole system.

**Ayper Seyyedbaily — back end (analysis and modeling), project lead.**
Led modeling and statistical validation with Emile: defined the evaluation contract and rejection rules,
chose 2026 as the primary sealed test, selected and obtained the data (MEDSL downloads, Census API pull with
the release-timing rule), set the design of the pipeline (features, baselines, experiments, bootstrap,
robustness) and directed and reviewed its implementation with AI assistance, initiated the extended model comparison, reproduced the
full pipeline on his own laptop, and owns the repository and submission.

**Emile Moyson — back end (analysis and modeling).**
Worked with Ayper on the analysis and model choice: the candidate models from class in both versions
(regularized linear, GAM and LightGBM in the main analysis; SVM, clustering and neural networks in the extended
comparison), the feature
groups and ablation design, and interpreting the 2022 backtest, the 2026 rejection and the extended comparison,
including the state-shock and education-pattern failure analysis.

**Randall Brown — front end (visualization, writing, presentation).**
Responsible for how the work is shown and told: the visualization approach (figures, county map, demo
output), the written narrative of the report, and the design and structure of the final presentation and
live-demo flow.

Each member adds below one concrete thing they personally verified or changed, then initials:
- Ayper: reproduced the full pipeline from a fresh clone on my own Windows laptop (commit `7ce3613`); all 12 tests passed and every headline number matched the report (AS)
- Emile: reproduced the full pipeline from a fresh clone on my MacBook Air (macOS 26.6.2, Apple silicon, Python 3.12.13, commit `02af951`); all 12 tests passed and every headline number matched. Found that macOS needs `brew install libomp` before LightGBM will run (EM)
- Randall: Reviewed all eight generated figures and verified that three 2026 county-margin error values matched the output tables and rebuilt report PDF after rounding (commit 02af951) ( RB )

*Change from the team contract:* the contract assigned data engineering to Randall and news sentiment and the
map to Emile. Roles were re-divided into back end (Ayper, Emile) and front end (Randall) once news
sentiment was dropped; the backup-owner rule (each area has a second person) still applied.
