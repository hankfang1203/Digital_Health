# ABI–AKI feature ablation · XGBoost trial 35

**13 December 2026 · MIMIC-IV 3.1 · updated_v1 · Development only**

Full Advanced outperformed each reduced feature set on average precision (AP) and AUROC in every validation fold. Restricting the model to nine static predictors reduced mean AP by **0.07038**. Of the targeted removals (C–F), excluding urine volume and monitoring coverage reduced mean AP the most (**0.02503**).

## Performance on the same five folds

The 2,201 development patients included 1,435 AKI cases. Each validation fold had 287 cases among 440 or 441 patients. Entries show equally weighted fold means ± sample SD. Higher AP and AUROC and lower Brier scores indicate better performance.

| Feature set | AP ↑ | AUROC ↑ | Brier ↓ |
| --- | ---: | ---: | ---: |
| A · Full Advanced | 0.83172 ± 0.01456 | 0.73332 ± 0.01161 | 0.19335 ± 0.00276 |
| B · Static only | 0.76134 ± 0.02831 | 0.62420 ± 0.03698 | 0.21626 ± 0.00721 |
| C · No creatinine | 0.82209 ± 0.01572 | 0.72153 ± 0.01383 | 0.19648 ± 0.00258 |
| D · No urine output | 0.80669 ± 0.01373 | 0.70850 ± 0.01442 | 0.19870 ± 0.00325 |
| E · Both groups removed | 0.80816 ± 0.01222 | 0.70647 ± 0.01538 | 0.19957 ± 0.00404 |
| F · No treatments | 0.81309 ± 0.01379 | 0.71111 ± 0.01431 | 0.19915 ± 0.00349 |

![Five-fold mean AP, AUROC and Brier scores for A–F on separate zoomed axes. Each bar label shows four decimal places.](figures/feature_ablation_20261213.png)

## Changes from full Advanced

Each difference compares a reduced model with A on the same validation patients. Subtract A first, then summarize the five paired differences. Negative ΔAP and ΔAUROC indicate lower discrimination. Positive ΔBrier indicates higher probability error.

| Comparison | Δ AP | Δ AUROC | Δ Brier |
| --- | ---: | ---: | ---: |
| B − A | −0.07038 ± 0.02898 | −0.10912 ± 0.03381 | +0.02291 ± 0.00568 |
| C − A | −0.00963 ± 0.00690 | −0.01179 ± 0.00501 | +0.00313 ± 0.00187 |
| D − A | −0.02503 ± 0.01010 | −0.02482 ± 0.00814 | +0.00535 ± 0.00170 |
| E − A | −0.02356 ± 0.00995 | −0.02685 ± 0.00805 | +0.00622 ± 0.00199 |
| F − A | −0.01863 ± 0.00919 | −0.02221 ± 0.01169 | +0.00580 ± 0.00344 |

- **Creatinine and urine output** · E removed both groups. Its mean AP exceeded D by 0.00147, with higher AP on three folds and lower AP on two. E had slightly lower mean AUROC and higher mean Brier than D. The joint loss cannot be inferred by adding the separate losses. E retains other relevant predictors, including blood urea nitrogen and CKD history.
- **Treatment features** · Removing the five treatment variables reduced mean AP by 0.01863. F improved Brier by 0.00014 on fold 4, the only improvement over A in 25 paired Brier comparisons. Recorded care may reflect illness severity. These contrasts cannot establish treatment effects.

## What stayed fixed

We predicted incident AKI after hour 24 through hour 168 or earlier exit. The cohort, eligibility criteria, labels and original fold assignments stayed fixed. We removed predictors before preprocessing and fitted the original rules using each training fold only. These include the 20% missingness filter, 1st and 99th percentile clipping, median imputation, scaling, numeric missingness indicators and one-hot encoding.

| Set | Candidate inputs before preprocessing | Candidates | Retained | Model columns |
| --- | --- | ---: | ---: | ---: |
| A | Full Advanced | 178 | 121 | 271–272 |
| B | Static Baseline only | 9 | 9 | 47–48 |
| C | Exclude mean, minimum, maximum, last, SD and slope of creatinine | 172 | 116 | 261–262 |
| D | Exclude urine volume and hours of coverage | 176 | 119 | 267–268 |
| E | Exclude all fields in C and D | 170 | 114 | 257–258 |
| F | Exclude completed fluid volume, vasopressors, ventilation, mannitol and hypertonic saline | 173 | 116 | 261–262 |

Every training fold already excluded creatinine slope because 49.6–51.3% of values were missing. C removed five retained values and their five missingness flags. The number of one-hot race columns varied by fold.

**Limits.** The [prespecified feature sets](../configs/training/final_evaluation.json) use the same folds that guided tuning and selection. Results are exploratory and conditional on settings optimized for A. Correlated measurements and changes in the columns sampled by XGBoost can affect the differences. The [urine timing limitation](../docs/EXPORT_PREPROCESSING.md#decisions-and-differences-to-review) remains. This analysis leaves the original model and cutoff unchanged.

## Verification

[Notebook 04](../notebooks/04_feature_ablation.ipynb) uses `04_feature_ablation/run_001` and the selection from `02_tuning_and_selection/run_002`. The [runner](../abi_aki/training/feature_ablation.py) used full-precision trial 35 parameters, seed 42 and four threads without retuning, recalibration or threshold selection.

A matched all 2,201 development probabilities and fold scores from `02_tuning/run_001` exactly before B–F ran. All 30 saved pipelines reproduced their validation predictions. Each patient contributed one out-of-fold probability per set. Independent calculations from the saved predictions confirmed all metrics, paired differences and sample SDs. No test records, test predictions or stage 03 artifacts were opened. The [run guide](../docs/MODEL_TRAINING_PLAN.md#feature-ablation) describes the local files and verification command.
