# What drives the ABI–AKI predictions?

**14 December 2026 · MIMIC-IV 3.1 · updated_v1 · XGBoost trial 35 · 2,201 development patients**

**Admission weight ranked first. Hours covered by usable urine records ranked second, while recorded urine volume ranked 25th.** The same distinction held across the five validation folds. Coverage ranked 1st–3rd and volume ranked 19th–34th.

The [frozen Step 03 model](FINAL_EVALUATION_20261213.md) predicts new AKI after ICU hour 24 through hour 168 or earlier exit. These explanations describe the patients used to fit the final model. We kept the held-out partition and saved test predictions closed.

## Which predictors move the score most?

SHAP stands for SHapley Additive exPlanations. Each contribution raises or lowers the model's baseline score of 0.6110 log-odds. Adding all contributions and applying the logistic function recovers the predicted probability. The average absolute contribution measures how far a feature typically moves the score, regardless of direction.

![Top 15 predictors by mean absolute SHAP contribution](figures/interpretation_importance_20261214.png)

| Predictor | Mean absolute SHAP | SHAP rank | Total gain rank | Validation rank range |
| --- | ---: | ---: | ---: | ---: |
| Admission weight | 0.2410 | 1 | 2 | 1–2 |
| Urine coverage | 0.2154 | 2 | 1 | 1–3 |
| Completed fluid volume | 0.1740 | 3 | 3 | 2–4 |
| Last verbal Glasgow Coma Scale score | 0.1381 | 4 | 5 | 3–11 |
| Age | 0.0885 | 5 | 4 | 4–7 |
| Recorded urine volume | 0.0278 | 25 | 8 | 19–34 |
| Last creatinine | 0.0079 | 72 | 91 | 54–109 |

**Completed fluid volume** is fluid input. It sums qualifying mL administrations started in the ICU, completed and recorded by hour 24. Its mean absolute SHAP of 0.1740 measures magnitude. We did not summarize signed XGBoost contributions by fluid amount.

## What do urine measurements and creatinine tell us?

The [analysis settings](../configs/training/interpretation.json) specify three features to examine the kidney-related groups from Step 04. Only coverage ranks in the SHAP top 20. **Coverage** counts first-day hours with usable urine intervals. **Recorded urine volume** sums urine output during those intervals. Zero coverage means that no usable interval was available. It does not establish zero urine production.

![Mean signed contribution by median first-day coverage, recorded volume and last creatinine](figures/interpretation_dependence_20261214.png)

- The shortest coverage group (median 0 hours) averaged **+0.5752** log-odds. The longest (median 23 hours) averaged **−0.2011**.
- Observed urine volume had a smaller association. The group with median 330 mL averaged +0.0154, compared with −0.0461 at 3,940 mL. The 180 patients with missing volume averaged +0.0955 for the combined predictor.
- Last creatinine contributions averaged −0.0130 at a group median of 0.5 mg/dL and +0.0134 at 1.6 mg/dL. The panels use different vertical scales.

Points summarize observed groups, with up to ten bins based on quantile ranks. We kept ties together, merged sparse bins and displayed missing values separately when at least 20 observations were available. These comparisons cannot establish the effect of changing care or monitoring.

**Missingness matters.** For urine volume the value column alone had mean absolute SHAP 0.0211 and its missingness flag 0.0107. The combined magnitude was 0.0278. We sum signed contributions before taking absolute values, so the two components can offset each other.

## How does this relate to feature ablation?

[Step 04](FEATURE_ABLATION_20261213.md) measured how much average precision (AP) changed after removing a group and refitting. Step 06 measures the same group's net contribution inside the unchanged final fit. For the chart, AP loss is full minus reduced.

![Mean absolute group contributions alongside Step 04 average precision loss](figures/interpretation_groups_20261214.png)

Urine output and coverage together had a mean absolute contribution of **0.2325**, compared with **0.0146** for the five retained creatinine summaries. Creatinine slope failed the missingness filter. Combining the groups gave 0.2340. Correlated measurements can share information, and their contributions can offset one another. Removing urine features alone led to the largest targeted AP loss (0.0250).

## Why do gain and SHAP differ?

Total gain adds the improvement in the training objective from tree splits using each predictor. SHAP summarizes the fitted model's contributions across development patients. Urine volume illustrates the difference. It ranked eighth by gain and 25th by SHAP. Twelve predictors appeared in both top-15 lists.

![Mean absolute SHAP and share of total gain for the top ten predictors by either measure](figures/interpretation_gain_20261214.png)

## How stable are the rankings?

Each saved Step 02 trial 35 model explained its own validation fold. We aligned predictors by name because fold-specific encoding yielded 271 or 272 columns. Six of the final model's top 15 appeared in every validation top 15. The standard deviation of first-day heart rate measurements ranked anywhere from 6th to 55th. The folds also guided tuning, so this is an exploratory stability check.

![SHAP rank across five validation folds for each of the final top 15](figures/interpretation_stability_20261214.png)

## Logistic regression comparison

The five saved L2-regularized logistic models (Step 02 trial 4) gave urine coverage and volume negative coefficients in every fold. These models remain development comparators. The table uses a one-training-fold-SD increase in each clipped, imputed continuous predictor, holding other predictors fixed.

![Top ten continuous terms by absolute median coefficient with direction, odds ratios and XGBoost SHAP ranks](figures/interpretation_coefficient_magnitudes_20261215.png)

**The two rankings agree most at the top.** We ranked 110 continuous logistic regression terms by the absolute value of each term’s median coefficient. XGBoost SHAP ranks 121 grouped predictors by mean absolute contribution. Both place admission weight, urine coverage and completed fluid volume first, in that order. Age and the last verbal GCS score swap fourth and fifth. Only these five features appear in both top tens.

Red indicates higher predicted odds and blue indicates lower predicted odds per SD. The odds ratio is exp(median β). For example, an odds ratio of 0.7545 for urine coverage means 24.55% lower predicted odds per SD. The corresponding probability difference depends on the starting probability. Neither ranking measures a feature’s incremental improvement in discrimination.

| Predictor | Median coefficient | Fold range | Odds ratio at median coefficient |
| --- | ---: | ---: | ---: |
| Admission weight | +0.3590 | +0.3205 to +0.4150 | 1.4318 |
| Urine coverage | −0.2817 | −0.2938 to −0.2535 | 0.7545 |
| Completed fluid volume | −0.2222 | −0.2639 to −0.1868 | 0.8007 |
| Recorded urine volume | −0.0709 | −0.0768 to −0.0653 | 0.9315 |
| Last creatinine | +0.0329 | +0.0145 to +0.0515 | 1.0334 |

![Median logistic regression coefficients and fold ranges for the ten largest continuous terms](figures/interpretation_coefficients_20261214.png)

The [notebook](../notebooks/06_interpretation.ipynb) also shows selected binary contrasts after accounting for the fitted scaling and clipping rules, missingness indicators and a pairwise recorded-sex contrast. We omitted race-level coefficients. Regularization, correlated features and overlapping training sets limit interpretation of these descriptive ranges.

## Limits and verification

- **Outcome definition.** The [urine criterion](../abi_aki/labels.py) uses a weight-normalized rate. The admission weight available at hour 24 and the retrospective reference weight can differ. Weight's high rank may partly reflect how the outcome is defined.
- **Observation and care.** Coverage may reflect measurement practices. The [timing audit](../docs/EXPORT_PREPROCESSING.md#decisions-and-differences-to-review) found that hiding late records changed volume or coverage in 14 retained patients across the cohort. Treatment records may reflect severity. Neither analysis establishes causality or external validity.
- **Method.** Global SHAP was prespecified. We used [exact native TreeSHAP](https://xgboost.readthedocs.io/en/release_3.2.0/python/python_api.html#xgboost.Booster.predict) with the fitted trees' path statistics. We grouped 119 numeric values with their missingness flags and 34 one-hot columns by source field, recovering 121 predictors from 272 columns. Group summaries add signed attributions within each patient before averaging magnitudes.
- **Checks.** We verified manifests, input hashes, model parameters and saved feature order. The largest probability reconstruction error in the final fit was 2.01 × 10⁻⁷. All five saved XGBoost and logistic regression pipelines reproduced their development probabilities within tolerance. An independent calculation checked the SHAP rankings, groups, binned means, gain totals and coefficient contrasts.
- **Scope.** No fitting, tuning, recalibration, threshold changes or test scoring. Patient-level explanations stayed in memory. The run saved only aggregate tables and provenance. [Run guide](../docs/MODEL_TRAINING_PLAN.md#interpretation) · [Settings](../configs/training/interpretation.json) · [Runner](../abi_aki/training/interpretation.py)
