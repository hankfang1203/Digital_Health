# ABI–AKI experiment protocol

Current version: **feature_schema_version 5; publication snapshot 2026-11-26**. Every rule below maps to a key in `abi_aki/default_config.json`; alternatives remain available as configuration switches for sensitivity analyses. Decisions explicitly confirmed by the user are marked (user); operational defaults chosen during implementation are marked (default).

## Time and population

The user-confirmed target is **ICU hour 0–24 -> new AKI in (24,168] hours**. Hour 24 belongs to the observation/early-AKI exclusion interval; hour 168 belongs to the outcome. The future horizon is 144 hours (six days), ending seven days after ICU admission. All times are relative to each patient's de-identified ICU admission timestamp.

Select the earliest ICU stay in the entire release for each subject BEFORE checking ABI eligibility. Age is anchor_age + ICU calendar year - anchor_year, strictly >18. Six overlapping ABI subtype flags are assigned from normalized ICD-9/10 codes in the associated admission. ICD-10 S06 subsequent-encounter/sequela codes are excluded; unspecified/chronic nontraumatic SDH and arterial stenosis without infarction are excluded. ICD-9 432.1 has no comparable acute/chronic distinction: this is an ascertainment limitation. The implemented dictionary is a versioned research phenotype, not a clinically adjudicated diagnosis. Code review and clinical review of the exported dictionaries are distinct.

ABI codes can identify a retrospective admission cohort; they cannot prove ABI caused ICU admission or was diagnosed before hour 24. Therefore subtype flags are used for cohort/subgroup descriptions, **not as model predictors**. Early confirmed ABI type can be added in a future study with timestamped diagnosis evidence. Current-admission ESRD-specific codes exclude cases; this too is retrospective ascertainment. Dialysis-dependence status must come from a prior discharged admission: current-admission dialysis encounters/status might be consequences of the outcome and do not exclude cases. CKD otherwise remains eligible. Static historical comorbidities require a prior admission discharged before the current hospital admission; zero means no documented prior code, not proven absence of disease. ICD-9 853 is unspecified intracranial hemorrhage, retained as TBI without assigning intracerebral location.

## Creatinine and RRT

- Serum creatinine: item 50912, mg/dL; recognized µmol/L units are divided by 88.4. Unrecognized/missing units are unusable for labels.
- At each measurement, compare only with earlier samples: minimum in preceding 48h for an increase >=0.3 mg/dL, and preceding seven days for ratio >=1.5. Never use a future admission-wide minimum or impute a missing baseline from future values.
- Stage 2: ratio >=2. Stage 3: ratio >=3, or creatinine >=4 mg/dL with an acute rise, or observed RRT. At a shared timestamp the maximum creatinine is used and no same-time value becomes an earlier baseline.
- Pre-ICU samples are linked by subject and time (including missing hadm_id), limited to seven days, and serve as comparison references. If no pre-ICU value exists, the earliest ICU-day-1 value is the reference (`creatinine_reference_policy=pre_icu_or_first_observation`; source is recorded).
- Early AKI is searched only from the start of the current encounter (min of hospital admission and ED registration) through hour 24 (`early_aki_scope=current_encounter`). Creatinine AKI that occurred and resolved before this encounter no longer excludes a patient.
- Whether "no AKI at hour 24" could be *demonstrated* (≥1 assessable ICU-day-1 creatinine within 24h of the landmark and ≥1 complete 6h urine window with a known weight) is recorded as `baseline_confirmed`, but by default only **observed** early AKI excludes (`baseline_requirement=observed_aki_only`, user). `confirmed` is a sensitivity analysis.
- RRT uses active dialysis procedures, selected active chart observations/CRRT mode and CRRT-specific input records; dialysis catheters alone are not AKI. RRT is recorded separately and implies stage 3 only in the non-ESRD study cohort. Some dialysis is incompletely documented; absence of these records is not independent clinical adjudication.
- Label times are retrospective physiological/procedure times. A result drawn before hour 24 but entered late can exclude prevalent AKI; it must NEVER become a feature available at hour 24.

## Urine and uncertainty

Use the MIT-LCP urine item list and subtract GU irrigant input from corresponding output at each timestamp. Negative net totals are unassessable, not clamped to zero. The **first record only anchors** the series (its collection start is unknown). Each later volume is assigned to the interval since the previous record and spread uniformly over it. Intervals longer than **6h** are treated as unobserved (`urine_max_gap_hours=6`, default; real-data gaps: median 1h, P95 4h, P99 9.6h). They are never treated as zero output. `null` (no cap, as in MIT-LCP `kdigo_uo.sql`) is a sensitivity option. Excluding a late feature timestamp can create an uncovered gap; it never introduces a post-24-hour value.

**Weight (user):** one fixed weight per stay. Use the latest measurement within **14 days before ICU admission**: chart admission/daily weight, often charted minutes before intime, or OMR outpatient "Weight (Lbs)". If none exists, use the earliest ICU weight within 7 days. At the hour-24 landmark only weights stored by hour 24 count. Evaluate windows at integer hours and urine chart endpoints. A fully covered 6h or 12h window with <0.5 mL/kg/h gives stage 1 or 2. <0.3 over 24h, or zero output over 12h, gives stage 3. Event time is the first evaluated qualifying time, at hourly/record resolution, not an exact clinical diagnosis timestamp.

**Outcome urine events must come from windows lying entirely after hour 24** (`uo_outcome_window=after_landmark`, default). The earliest urine outcome event is therefore at hour 30. A patient whose only post-landmark urine criterion depends on pre-landmark output is labelled `excluded_evolving_at_landmark`.

**Follow-up (user):** follow only the index ICU stay up to hour 168: (24h, min(ICU discharge, hospital discharge, death, 168h)]. MIMIC-IV records urine output only in the ICU, so ward follow-up would change the definition.
- **Alive ICU discharge without observed AKI is a negative** (`outcome_followup=icu_discharge`).
- **Death without observed AKI is censored** and excluded.
- A negative also needs adequate observation; otherwise it is `unknown_outcome` and excluded:
  - ≥1 assessable post-landmark creatinine;
  - creatinine sampling gaps ≤36h;
  - a last creatinine within 24h of follow-up end;
  - ≥1 complete 6h urine window for every ICU day (days 2–7) with ≥6h of follow-up.

These sampling rules are research ascertainment assumptions, **not KDIGO diagnostic rules**. A negative means no detected AKI under these observation rules.

## Sensitivity and comparator analyses

Implemented as label-only switches and produced by `scripts/relabel.py` from saved events, without re-extraction:
- **S1** `aki_criteria=creatinine_only`: urine criteria are ignored for early exclusion, outcome and observation requirements.
- **S2** `outcome_min_stage=2`: the outcome is KDIGO stage ≥2. The early-AKI exclusion still uses any stage, so the base cohort is identical.
- **S3** `baseline_requirement=confirmed`: also excludes patients whose absence of AKI at hour 24 could not be demonstrated.
- **G (Gu-style comparator)**: `outcome_design=icu_any_time`, `training_baseline=all_in_icu`. The outcome is AKI at any time during the ICU stay, early AKI is not excluded, and negatives have no observation requirement. Same features. This quantifies the performance gain caused by early-AKI leakage in ICU-wide designs such as Gu et al. 2026.
- `outcome_followup=full_horizon` reproduces the earlier rule, under which leaving ICU before 168h is censored.

## Features and experiments

Numeric events require both charttime in [0,24h] and a nonmissing storetime <=24h. No missing storetime fallback. Aggregate mean/min/max/last/population SD/slope per concept. Schema-v5 Baseline includes age/sex/race, admission_weight_kg available by hour 24, documented pre-admission comorbidities and history availability. Advanced includes those static fields PLUS all first-day dynamic vitals, weight, renal/electrolyte/general labs, CK/myoglobin/numeric urine protein, urine coverage/volume, completed fluid volume, documented vasopressor/ventilation, GCS components, ICP, mannitol and hypertonic saline exposure. Do not invent a normal GCS verbal score for intubation.

Medication exposure requires a positive, non-Rewritten administration started within 0–24h and recorded by hour 24. Completed-fluid volume additionally requires endtime <=24h; it is explicitly **not total fluid input** for ongoing infusions. Procedure ventilation is documented early exposure, not a claim of complete ventilation ascertainment. Drug mappings are found from explicit dictionary labels and saved for inspection. Numeric urine protein excludes nonnumeric dipstick categories. Missing features remain missing.

One frozen 60/20/20 stratified subject split is shared across six primary LR/RF/XGBoost experiments and the optional two exploratory MLP experiments. MLP is excluded from primary model selection. Pipeline preprocessing is fit inside each training CV fold; model grids and missingness settings are stored. No feature or threshold selection on test. Primary model selection metric is validation average precision; AUPRC is reported as AP. RF/LR use class weights, XGBoost fits negative/positive weighting within each training fold. No SMOTE or LASSO is required in this first version.

Inference consumes the extracted feature schema, not unprocessed clinical records; saves probability of class 1, validation threshold, class decision and time-window metadata. A separate eligibility_status is computed using only observations available by hour 24, including prior creatinine references and urine availability. It never depends on future label status. Rows with AKI already known at hour 24 (or not in ICU) remain in the output with a reason and blank probability. Rows whose baseline cannot yet be confirmed are scored and flagged (`baseline_confirmed_at_prediction=False`). Training cohort membership follows the retrospective label (`training_baseline=retrospective`, default), while model inputs remain restricted to data stored by hour 24. Research scores are not a prospectively validated clinical risk calculator.

The two primary entrypoints are preprocess.py and train_inference.py. --feature-set baseline|advanced|both chooses the experiment; saved-model inference reuses its own feature set and rejects a conflicting request. Completed preprocessing is reused with compatible settings. --model-output chooses a destination for the complete fitted bundle. --trained-model uses only features.csv and the stored bundle, without calling fit or reading future labels; a missing model fails explicitly. New experiment directories preserve earlier results.

Test outputs include ROC/PR/calibration, Brier, sensitivity/specificity/PPV/NPV/F1, 95% patient-bootstrap intervals for AUROC/AP/Brier, paired static-baseline-vs-advanced bootstrap differences, exploratory DCA, subgroup metrics, group descriptive statistics, permutation importance and global/individual SHAP. XGBoost uses its native TreeSHAP contributions (raw margins); RF uses SHAP TreeExplainer (positive-class probability) and LR uses LinearExplainer (log odds). Test bootstrap is internal uncertainty, not external validation. The best model is never assumed to be XGBoost.

## Source methods

- Gu et al., Frontiers in Medicine 2026: https://doi.org/10.3389/fmed.2026.1712221 (TBI, 24h features, ICU-wide outcome, early AKI not excluded; see docs/LITERATURE_REVIEW.md).
- KDIGO 2012: https://kdigo.org/wp-content/uploads/2016/10/KDIGO-2012-AKI-Guideline-English.pdf
- MIT-LCP clinical concepts: https://github.com/MIT-LCP/mimic-code/tree/main/mimic-iv/concepts (KDIGO, urine output, RRT, vitals; independently implemented conservative variant, not a verbatim SQL reproduction).
- MIMIC-IV 2.2: https://physionet.org/content/mimiciv/2.2/
