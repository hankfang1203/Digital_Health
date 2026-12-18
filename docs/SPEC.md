# Confirmed project specification

Current specification confirmed with the user; updated 2026-10-27 (Asia/Taipei). This supersedes the initial 6h/48h and baseline-plus-ABI design.

1. Build a working local Python project under Digital_Health: preprocessing, training, inference, analysis.
2. Use the supplied Frontiers 2026 paper as a methodological reference, project planning notes for broad ABI inclusion. This is an adaptation, not exact replication.
3. MIMIC-IV only for the first version. Current local release is 2.2. Mark missing/incomplete files and skip dependent real-data steps. Do not alter downloads or borrow patient subsets from unrelated projects.
4. Keep each patient's first ICU stay; adult age >18 follows the PDF. ABI covers acute TBI, epidural/subdural/subarachnoid/intracerebral hemorrhage and acute ischemic stroke, with overlapping subtypes allowed. Use retrospective ICD ascertainment and document its limitations.
5. (Updated 2026-11-25; see PROTOCOL.md for operational detail.) Index at ICU admission. Use static information known before/at admission, plus (for Advanced) dynamics measured in 0–24h AND available by hour 24. Predict NEW AKI in (24h,168h], a 144-hour future interval. Exclude patients with AKI **observed** by hour 24 (user 2026-11-25: incomplete first-day data alone does not exclude; whether the absence of AKI was demonstrable is recorded as `baseline_confirmed` for sensitivity analysis). Weight counts if measured within 14 days before ICU admission (user 2026-11-24).
6. Follow only the index ICU stay (user 2026-11-25). **Alive ICU discharge before hour 168 without observed AKI is a negative**; death without AKI is censored. Follow-up does not extend into a ward or later ICU stay (MIMIC-IV has no ward urine output). AKI uses creatinine plus urine output, with renal replacement therapy separately flagged. Missing urine must never imply normal or anuria. Death before day 7 without AKI is censored. A negative needs adequate observation; otherwise the outcome is unknown and is never relabelled negative. Sensitivity analyses: creatinine-only AKI, KDIGO stage ≥2 outcome, confirmed-baseline cohort, and an ICU-wide (Gu-style) comparator.
7. Patient-level train/validation/test split. Train-only preprocessing, including training-fold imputation, outlier handling and data-dependent feature filtering. No held-out selection or fitted preprocessing leakage.
8. Schema-v5 implementation update: compare Baseline (age, sex, race, admission_weight_kg known by hour 24, prior CKD/diabetes/hypertension/hyperlipidemia and history-availability indicator) versus Advanced (those static features plus all first-day measurements and treatments), using LR, RF, XGBoost, with identical patient splits. Admission discharge diagnoses are not automatically early-available predictors.
9. Evaluate AUROC, AUPRC, calibration and SHAP. Provide group differences, performance metrics, uncertainty and interpretable outputs. Record positive class, score and threshold policy. Select model/threshold before test evaluation.
10. Run the code-review skill after implementation, with separate Standards and Spec reviews. Fix actionable findings and document any unresolved limitations.
11. Also create a standard research proposal with introduction, motivation, research questions, experiments/methods, expected outcomes and references. Do not invent sample counts or clinical performance from synthetic tests.
12. User interface refinement: expose one preprocess.py entry point that runs once and saves reusable data; expose one train_inference.py entry point reading that directory. Save the trained model to a configurable path. --trained-model PATH must use the existing model for inference only, with no retraining. Missing model path is an error, not silent fallback to training.

13. Expose --feature-set baseline|advanced|both in train_inference.py. Inference defaults to the set stored in the model; an explicitly requested different set must fail. Data/schema/time-window mismatches must fail. Schema-v5 Baseline adds admission_weight_kg available by hour 24; other first-day physiologic, lab, urine and treatment measurements remain Advanced.

## Operational choices

- 60/20/20 stratified patient split, seed 42; training-only 5-fold grid search; validation AP selects the experiment and validation Youden J selects its threshold.
- Missing fraction >20% is filtered within training/CV folds; 1st/99th percentile clipping, median imputation, missing indicators, standard scaling and one-hot encoding.
- Class weighting rather than SMOTE; probabilities are not automatically calibrated. Calibration plots/Brier and exploratory DCA report limitations.
- Urine interval and creatinine ascertainment rules are explicit in PROTOCOL.md. These conservative research rules need coverage analysis and clinician review before interpretation.
- SOFA and time-series CNN are later extensions, not the final user-confirmed first-version workflow.
