# Early Prediction of Incident Acute Kidney Injury in Patients with Acute Brain Injury Using Clinical and Neurological Features

**Research Proposal | Version 3.0 (English) | November 25, 2026**

Study design: Retrospective cohort study and machine learning model development using MIMIC-IV.

## Abstract

Patients with acute brain injury (ABI) may develop acute kidney injury (AKI) during intensive care. Identifying future AKI risk from early clinical information may support risk stratification and closer monitoring. This study will use MIMIC-IV version 2.2 to identify adults with ABI during their first recorded intensive care unit (ICU) stay. Data measured during the first 24 hours of ICU admission and available by the 24-hour prediction landmark will be used to predict incident AKI after hour 24 and through day 7 (hour 168). AKI will be operationalized using the serum creatinine and urine output criteria of the Kidney Disease: Improving Global Outcomes (KDIGO) guidelines; renal replacement therapy (RRT) will also be recorded separately. Only AKI observed by the landmark is excluded; patients who leave the ICU alive without AKI are negatives, while death without AKI and inadequately observed outcomes are retained as censored or unknown states rather than assigned negative labels. A static Baseline feature set will be compared with an Advanced feature set combining static characteristics and first-day dynamic clinical data. Logistic regression, random forest, and XGBoost will be evaluated using patient-level splits and training-only preprocessing. Evaluation will include discrimination, calibration, decision curve analysis, and SHAP explanations. The expected contribution is a reproducible framework for assessing whether first-day dynamic information improves prediction beyond static patient characteristics. Real-data cohort extraction has been completed (1,990 analyzable patients; Section 4.9); model results will be reported separately.

**Keywords:** acute brain injury; acute kidney injury; MIMIC-IV; KDIGO; machine learning; explainable artificial intelligence.

## 1. Introduction

Acute brain injury encompasses traumatic brain injury (TBI), intracranial hemorrhage, and acute ischemic stroke. Care for these patients involves neurological assessment as well as the management of systemic hemodynamics, electrolytes, fluid balance, and kidney function. Interactions between the brain and kidneys may involve circulatory, inflammatory, and treatment-related mechanisms, making AKI an important complication in neurocritical care. [1](https://doi.org/10.1186/s13054-023-04632-1)

Previous studies have applied machine learning to AKI prediction in patients with brain injury. Gu and colleagues compared models and applied SHAP interpretation in a MIMIC-IV TBI cohort, providing a methodological foundation for model comparison, discrimination, calibration, and interpretability. Their study used first-24-hour data and an ICU-stay AKI outcome. That design did not exclude AKI already present during the feature window. In our MIMIC-IV ABI cohort, 65% of ICU-stay AKI events under such a definition occurred before hour 24 (median 16.6 hours), so first-day predictors partly recognize existing AKI. The present proposal instead excludes AKI observed at or before the 24-hour landmark and defines a subsequent outcome window ending on day 7; an ICU-wide comparator is retained to quantify the difference. [2](https://doi.org/10.3389/fmed.2026.1712221)

Building on the research proposal supplied by Hong-Jie Jhou [9], this study extends the population to multiple ABI subtypes and explicitly separates the feature observation period from the outcome period. Its central question is whether dynamic clinical information from the first ICU day provides reproducible predictive value beyond static patient characteristics.

## 2. Motivation and Significance

Three methodological issues motivate this work. First, including creatinine, urine output, or treatment information recorded after AKI onset can turn a prediction task into recognition of an existing condition. A fixed prediction landmark and explicit data availability rules are therefore essential. Second, the incremental value of dynamic features should be assessed using the same patients, data splits, and model families. Third, MIMIC-IV reflects routine clinical practice: missing laboratory measurements or urine output records do not establish normal kidney function. Outcome ascertainment and data availability must be addressed before model fitting.

The proposed study will provide a clearly timed prediction design, retain uncertain labels, and use paired comparisons to quantify the additional value of first-day dynamic information. It does not assume that complex models will outperform logistic regression, and it will not interpret retrospective predictive associations as causal treatment effects.

## 3. Objectives and Research Questions

**Primary objective:** Develop a reproducible model that uses information available during the first 24 ICU hours to predict incident AKI after hour 24 and through hour 168 in patients with ABI.

1. **RQ1: Data availability and event frequency.** How many patients have sufficient information to establish the absence of AKI at the 24-hour landmark? What proportion of eligible patients with ascertainable outcomes develop AKI during the prediction window?
2. **RQ2: Patient characteristics.** How do early demographics, vital signs, laboratory measurements, and neurological characteristics differ between patients with and without subsequent AKI?
3. **RQ3: Incremental predictive value.** Does the Advanced feature set improve performance over the static Baseline feature set under identical patient splits? How do logistic regression, random forest, and XGBoost differ in discrimination and calibration?
4. **RQ4: Model interpretation.** Which features contribute most strongly to model predictions, and are these patterns consistent across models and ABI subgroups?

The primary hypothesis is that first-day dynamic features improve prediction relative to static features alone. If confidence intervals for performance differences include zero, the study will report that a clear improvement was not demonstrated.

## 4. Methods and Experimental Design

### 4.1 Study Design and Data Source

This retrospective cohort study will initially use **MIMIC-IV version 2.2**. The hospital and ICU modules provide demographics, admissions, ICD diagnoses, laboratory results, vital signs, fluid inputs and outputs, and procedure records. Dataset structure and use will follow the official documentation and the original dataset publication. [3](https://physionet.org/content/mimiciv/2.2/) [4](https://doi.org/10.1038/s41597-022-01899-x)

Real-data analyses will begin only after required files pass integrity and schema checks. Missing or incomplete tables will be explicitly flagged, and dependent steps will be skipped. Patient subsets from unrelated projects will not be substituted. Clearly identified synthetic data may be used to validate software execution; synthetic sample sizes and performance scores will not be reported as clinical findings.

### 4.2 Study Population and Eligibility

**Inclusion criteria:** Age greater than 18 years; the earliest recorded ICU stay for each patient; and a predefined ICD-9 or ICD-10 diagnosis of acute TBI, epidural or subdural hemorrhage, subarachnoid hemorrhage, intracerebral hemorrhage, or acute ischemic stroke during the corresponding hospitalization. ABI subtype indicators may overlap.

**Exclusions or separately reported states:**
- AKI observed (by creatinine, urine output or RRT) at or before hour 24 within the current hospital encounter;
- documented end-stage kidney disease or dialysis dependence;
- failure to remain alive and in the index ICU through the prediction landmark;
- a urine-output AKI window that spans the landmark;
- death before day 7 without observed AKI (censored);
- insufficient event-free observation for outcome ascertainment (unknown).

Incomplete first-day data alone do not exclude a patient, because a prediction model would be applied to every patient without known AKI at hour 24. Whether the absence of AKI could be demonstrated is recorded and examined in a sensitivity analysis. Censored and unknown cases are shown in the cohort flow diagram and are not treated as AKI-negative observations.

ICD codes support retrospective cohort identification but do not establish that ABI was the primary reason for ICU admission or that the diagnosis was known by hour 24. ABI subtypes without early timestamp evidence will therefore be used for description and subgroup analysis rather than as predictive features. The final report will document code lists and limitations in distinguishing acute from chronic conditions.

### 4.3 Prediction Timeline and Primary Outcome

| Component | Definition |
|---|---|
| Time origin | ICU admission, t = 0 |
| Feature observation period | 0 ≤ t ≤ 24 hours; information must also be available by hour 24 |
| Prediction landmark | t = 24 hours |
| Outcome window | 24 < t ≤ min(ICU discharge, 168 hours); follow-up is limited to the index ICU stay |
| Primary outcome | First fulfillment of the operational KDIGO AKI definition within the outcome window |
| Outcome classes | AKI = 1; alive ICU discharge or day 7 without detected AKI, with adequate observation = 0 |

Creatinine and urine output may contribute to both early features and subsequent outcome assessment, but their time windows will remain distinct. Measurement time and record availability time will both be checked for laboratory and charted features. Information entered after the landmark will not be included in the model inputs available at that landmark.

### 4.4 AKI Definition and Incomplete Observation

AKI will be defined with reference to KDIGO 2012: an increase in serum creatinine of at least 0.3 mg/dL within 48 hours, an increase to at least 1.5 times the reference value within seven days, or urine output below 0.5 mL/kg/hour for at least six hours. Severity will be assessed using creatinine, urine output, and RRT records, with RRT also retained as a separate indicator. Reference creatinine values will be drawn only from preceding information; a future minimum from the hospitalization will not be used as the baseline. [5](https://kdigo.org/wp-content/uploads/2016/10/KDIGO-2012-AKI-Guideline-English.pdf)

Clinical concept extraction will draw on the MIT-LCP MIMIC Code Repository while applying this study's timing and conservative coverage rules. [6](https://github.com/MIT-LCP/mimic-code/tree/main/mimic-iv/concepts) Urine output assessment will account for body weight, recording intervals and irrigation fluid. One fixed weight per stay is used: the latest measurement within 14 days before ICU admission (including outpatient records), otherwise the earliest ICU weight. Missing urine records will not be interpreted as zero output. The first record only anchors the series. Each later volume is spread over the interval since the previous record, and intervals longer than six hours are treated as unobserved. Six-, twelve- and twenty-four-hour windows are assessed at hourly and recording timestamps. Outcome urine events must come from windows lying entirely after hour 24. These are operational assumptions for intermittent records, not a claim of continuous physiological monitoring.

Follow-up remains within the index ICU stay because MIMIC-IV records urine output only in the ICU. A negative outcome requires alive ICU discharge or reaching hour 168 without detected AKI, with adequate observation:
- at least one post-landmark creatinine;
- creatinine sampling gaps of no more than 36 hours;
- a creatinine value within 24 hours of follow-up end;
- at least one complete six-hour urine window on each ICU day.

These are ascertainment rules rather than additional KDIGO diagnostic criteria. Death before hour 168 without prior AKI is censored. The resulting selection effects will be explicitly reported.

### 4.5 Feature Construction

| Feature group | Planned variables |
|---|---|
| Baseline: static characteristics | Age, sex, race, historical CKD, diabetes, hypertension, hyperlipidemia, and availability of prior history; comorbidities must be supported by records from hospitalizations completed before the current hospital admission |
| Advanced additions: dynamic measurements | Heart rate, blood pressure, respiratory rate, oxygen saturation, temperature, weight, creatinine, blood urea nitrogen, electrolytes, glucose, lactate, and other available laboratory measurements |
| Advanced additions: fluid balance and support | Urine output and recording coverage, completed fluid inputs, and early documented vasopressor use and mechanical ventilation |
| Advanced additions: neurological and treatment variables | Glasgow Coma Scale components, intracranial pressure, mannitol use, and hypertonic saline use |

The Baseline set will contain only static background information. It will exclude creatinine, urine output, vital signs, neurological measurements, and post-admission treatments. Both feature sets will be evaluated at hour 24 in the same eligible patients. The Advanced set will add dynamic measurements from the first ICU day, summarized as mean, minimum, maximum, last value, standard deviation, and trend where applicable. Retention of sparsely measured variables will depend on missingness in the training data.

Future infections, summaries not fully available by hour 24, and discharge diagnoses without evidence of early availability will not be used as early predictors. Text and imaging models are outside the initial scope.

### 4.6 Data Splitting and Preprocessing

Patients will be assigned to training, validation, and test sets in a 60%/20%/20% ratio, stratified by AKI outcome. No patient will appear in more than one partition. All six primary experiments will use the same split.

Data-dependent preprocessing will be fitted exclusively on training data, including within each cross-validation fold. Steps will include removing features with more than 20% missingness, clipping numerical values at the 1st and 99th percentiles, median imputation, missingness indicators, scaling, and categorical encoding. Class imbalance will be addressed using weights derived within training folds. Model selection and classification threshold selection will use the validation set; test evaluation will occur after these choices are frozen.

### 4.7 Models and Experiments

| Experiment | Feature set | Model |
|---|---|---|
| E1 / E2 / E3 | Baseline: static features only | Logistic regression / random forest / XGBoost |
| E4 / E5 / E6 | Advanced: static plus 0–24-hour dynamic features | Logistic regression / random forest / XGBoost |

Logistic regression will provide an interpretable benchmark, while random forest and XGBoost will assess nonlinear relationships and interactions. XGBoost will follow the methodology described in its original publication. [7](https://arxiv.org/abs/1603.02754) Hyperparameters will be selected through five-fold cross-validation and a limited grid search within the training set. If event counts are insufficient, a feasible number of folds will be selected and disclosed. Validation-set average precision will be the primary criterion for selecting the final model.

**Primary analysis:** Within each model family, compare average precision and AUROC between Advanced and Baseline features using paired patient-level bootstrap confidence intervals. Discrimination, calibration, and stability will also be compared across the six experiments.

**Sensitivity and comparator analyses (implemented as label-only switches):**
- S1: creatinine-only AKI.
- S2: KDIGO stage ≥2 outcome.
- S3: restriction to patients whose absence of AKI at hour 24 could be demonstrated.
- G: a Gu-style comparator that predicts AKI at any time during the ICU stay without excluding early AKI.

Further planned variants include alternative urine interval caps, feature missingness thresholds, dependence on renal features, and ABI and CKD subgroups. SOFA will be considered as a comparator only after all required components can be computed from information available within the same 0–24-hour window.

### 4.8 Evaluation and Interpretation

Primary performance measures will be area under the precision–recall curve, summarized using average precision, and AUROC. Additional measures will include sensitivity, specificity, positive and negative predictive values, F1 score, accuracy, Brier score, and calibration curves. The classification threshold will be selected using validation-set Youden's J statistic and then fixed. Patient-level bootstrap resampling with 1,000 replicates will estimate 95% confidence intervals for key metrics and incremental feature-set differences.

Decision curve analysis will provide an exploratory assessment of potential clinical utility. Probabilities from class-weighted models will not be assumed to be clinically usable risks without further calibration and validation. SHAP will support global feature attribution and explanations of individual predictions, complemented by permutation importance. These explanations describe model associations rather than causal effects. [8](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html)

RQ1 will be addressed through a cohort flow diagram and counts for each eligibility and outcome state. RQ2 will use medians, interquartile ranges, proportions, and missingness summaries; any inferential comparisons will be prespecified once sample feasibility is established. Subgroup analyses will be exploratory, and small-sample differences will not be treated as confirmed evidence of differential performance.

### 4.9 Sample Size and Feasibility

All available patients meeting the prespecified criteria are considered. Cohort extraction from MIMIC-IV 2.2 (November 2026) yielded the following flow (exclusions are sequential):
- **Start:** 7,580 adults with acute ABI in their first ICU stay.
- **Excluded:**
  - 136 with ESRD in the index admission;
  - 8 with prior dialysis dependence;
  - 1,428 who left the ICU or died within 24 hours;
  - 2,422 with AKI observed by hour 24;
  - 65 with a urine AKI window spanning the landmark;
  - 85 who died before day 7 without AKI;
  - 1,446 with insufficient observation.
- **Analyzed:** 1,990 patients, of whom 1,224 (61.5%) developed AKI and 766 did not.

Of the AKI events, 966 were first detected by urine output and 258 by creatinine. Under the creatinine-only definition (S1), incidence was 16.6% (625/3,755). This is consistent with published creatinine-only and combined-criteria ABI cohorts. Protocol revisions were made for documented feasibility reasons before any model was evaluated, and were not made to improve performance scores.

## 5. Expected Outcomes and Deliverables

1. A reproducible ABI–AKI research pipeline with explicit prediction timing, integrity checks, and handling of uncertain labels.
2. A cohort flow diagram, feature and outcome availability summaries, and an incident AKI proportion with a clearly defined denominator.
3. Results for six model–feature combinations and estimates of the incremental value of Advanced features over the static Baseline, regardless of whether improvement is demonstrated.
4. Reusable preprocessed data, a training interface supporting Baseline and Advanced experiments, saved-model inference, and ROC, precision–recall, calibration, decision curve, and SHAP outputs.
5. An analytical report to support subsequent external validation and clinical research discussion.

The implementation will separate one-time data preparation in `preprocess.py` from training and inference in `train_inference.py`. The latter will read a prepared data directory, support feature-set selection, save trained models to a specified path, and perform inference without retraining when a saved model is supplied through `--trained-model`.

**These are expected research outputs, not completed clinical results.** Successful synthetic-data execution establishes that specified software paths run; it does not establish clinical effectiveness.

## 6. Limitations and Risk Management

A single data source limits external generalizability, and retrospective ICD coding cannot fully establish early diagnosis or the reason for ICU admission. Reliable pre-admission renal references may remain unavailable despite a 24-hour observation period. Conservative negative-label requirements may reduce sample size and introduce selection bias. Urine output, weight, and treatment records may be incomplete, and recording-interval assumptions will require case-level checks.

Early death introduces informative censoring, and fixed-horizon binary classification does not fully account for competing risks. AKI occurring after transfer out of the ICU is not ascertained, so negatives mean no AKI during the observed ICU stay. Most AKI events meet only the urine output criterion; therefore creatinine-only and stage ≥2 results are reported alongside the primary definition. Models may also learn patterns of monitoring and treatment intensity rather than physiological risk alone.

The study will report exclusion reasons and missingness, preserve consistent data splits, restrict access to the test set during model selection, and avoid causal interpretations of SHAP values. External validation, longitudinal models, and prospective evaluation are planned directions for future work.

## 7. Ethics and Data Management

The study will use de-identified MIMIC-IV data obtained through authorized access and handled according to the applicable data use agreement. Raw patient data and patient-level derived files will not be included in public code repositories. Public materials will focus on code, methods, and synthetic examples. Any requirement for institutional review or a formal exemption determination will be addressed under the rules of the conducting institution; this proposal does not itself assert an exemption. The models are intended for retrospective research at this stage.

## 8. Tentative Timeline

The schedule below begins after the required dataset files have been downloaded and verified.

| Period | Planned activities |
|---|---|
| Weeks 1–2 | Assess data availability; review ABI codes and AKI labels; confirm cohort flow |
| Weeks 3–4 | Construct features and patient splits; evaluate static Baseline models and preprocessing |
| Weeks 5–6 | Complete the six experiments, calibration, interpretation, and paired comparisons |
| Weeks 7–8 | Conduct sensitivity and subgroup analyses; document limitations; prepare the report and manuscript draft |

## 9. References

1. Husain-Syed F, Takeuchi T, Neyra JA, et al. Acute kidney injury in neurocritical care. Critical Care. 2023;27:341. https://doi.org/10.1186/s13054-023-04632-1
2. Gu Z, Qian K, Wang X, Li M, Zhang B. Comparative machine learning to predict acute kidney injury in traumatic brain injury: a MIMIC-IV cohort with SHAP interpretation. Frontiers in Medicine. 2026;13:1712221. https://doi.org/10.3389/fmed.2026.1712221
3. Johnson A, Bulgarelli L, Pollard T, Horng S, Celi LA, Mark R. MIMIC-IV (version 2.2). PhysioNet. 2023. https://doi.org/10.13026/6mm1-ek67
4. Johnson AEW, Bulgarelli L, Shen L, et al. MIMIC-IV, a freely accessible electronic health record dataset. Scientific Data. 2023;10:1. https://doi.org/10.1038/s41597-022-01899-x
5. Kidney Disease: Improving Global Outcomes (KDIGO) Acute Kidney Injury Work Group. KDIGO Clinical Practice Guideline for Acute Kidney Injury. Kidney International Supplements. 2012;2:1–138. https://kdigo.org/wp-content/uploads/2016/10/KDIGO-2012-AKI-Guideline-English.pdf
6. MIT Laboratory for Computational Physiology. MIMIC Code Repository: MIMIC-IV clinical concepts. Accessed October 26, 2026. https://github.com/MIT-LCP/mimic-code/tree/main/mimic-iv/concepts
7. Chen T, Guestrin C. XGBoost: A Scalable Tree Boosting System. Proceedings of KDD. 2016:785–794. https://doi.org/10.1145/2939672.2939785
8. Lundberg SM, Lee SI. A Unified Approach to Interpreting Model Predictions. Advances in Neural Information Processing Systems. 2017;30. https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html
9. Jhou HJ. Machine learning algorithms for prediction of acute kidney injury in neurocritically ill patients with acute brain injury. Unpublished 19-page research proposal slide deck supplied by the user; publication year not specified.
