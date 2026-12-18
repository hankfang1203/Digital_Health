# Internal evaluation of XGBoost for AKI after acute brain injury

**13 December 2026 · MIMIC-IV 3.1 · updated_v1 · 03_final_evaluation/run_001**

Among 390 held-out patients, 254 developed AKI after ICU hour 24 through hour 168 or earlier exit. The model flagged 157 of these cases and missed 97. **Of 193 patients below the cutoff, 97 developed AKI (50.3%).** The negative predictive value was 49.7%.

## Model and data

[Selection](../notebooks/02_tuning_and_selection.ipynb) used five fixed development folds. CatBoost led mean AP by 0.000551. After reviewing the development results, we chose XGBoost trial 35 for its higher mean AUROC, lower Brier score and calibration slope closer to one. This was a post-hoc decision before test evaluation.

We refitted preprocessing and XGBoost on all 2,201 development patients and scored the disjoint test set once. Of 178 candidate predictors, 121 survived the missingness rule, resulting in 272 encoded inputs. We kept the original probabilities. We flagged risk ≥ `0.7019386887550354` using the cutoff that maximized Youden’s J on the development out-of-fold predictions.

## Test performance

| Measure | Estimate | 95% bootstrap interval |
| --- | ---: | ---: |
| Average precision | 0.8188 | 0.7658 to 0.8722 |
| AUROC | 0.7125 | 0.6599 to 0.7646 |
| Brier score | 0.2017 | 0.1820 to 0.2218 |
| Observed AKI rate | 0.6513 | 0.6026 to 0.7026 |
| Mean predicted risk | 0.6614 | 0.6441 to 0.6792 |
| Calibration-in-the-large | -0.0520 | -0.2817 to 0.2026 |
| Joint intercept | 0.0025 | -0.3159 to 0.2921 |
| Joint slope | 0.9115 | 0.6485 to 1.2354 |
| Sensitivity | 0.6181 | 0.5620 to 0.6783 |
| Specificity | 0.7059 | 0.6268 to 0.7823 |
| Positive predictive value | 0.7970 | 0.7398 to 0.8525 |
| Negative predictive value | 0.4974 | 0.4226 to 0.5672 |
| Accuracy | 0.6487 | 0.6000 to 0.6974 |
| Balanced accuracy | 0.6620 | 0.6127 to 0.7103 |
| F1 | 0.6962 | 0.6469 to 0.7438 |
| Fraction flagged | 0.5051 | 0.4590 to 0.5564 |

The 95% intervals use percentiles of 2,000 patient bootstrap samples with replacement and seed 42. Each draw preserved the pairing of predictions and outcomes. Intervals are conditional on the trained model and cutoff. They exclude uncertainty from development and selection.

| Observed | Flagged | Below cutoff | Total |
| --- | ---: | ---: | ---: |
| AKI | 157 | 97 | 254 |
| No AKI | 40 | 96 | 136 |
| Total | 197 | 193 | 390 |

Mean risk exceeded observed incidence by 1.0 percentage point. The calibration slope interval spans one. Local gaps remained, with 62.2% predicted versus 48.7% observed in the fourth risk decile. Each decile included 39 patients. The joint regression and calibration-in-the-large estimate describe calibration without modifying predictions.

The exploratory decision curve gave net benefit of 0.161 for the model, −0.170 for monitoring all and zero for monitoring none at the frozen cutoff. This comparison uses an assumed tradeoff between false positives and missed cases. It does not establish a clinical intervention threshold.

## Limits and supporting material

This retrospective internal test uses the same data source as development and requires an assessable outcome. The [urine timing audit](../docs/EXPORT_PREPROCESSING.md#decisions-and-differences-to-review) found that hiding late records changed urine volume or coverage for 14 retained patients across the cohort. Generalization to other settings remains untested.

The [executed notebook](../notebooks/03_final_evaluation.ipynb) contains the ROC, precision–recall, calibration and decision curves. The [analysis plan](../docs/MODEL_TRAINING_PLAN.md#final-evaluation) documents run verification, feature ablation, subgroup analysis and interpretation.
