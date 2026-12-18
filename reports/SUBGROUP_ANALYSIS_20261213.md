# ABI–AKI subgroup analysis · XGBoost trial 35

**13 December 2026 · MIMIC-IV 3.1 · updated_v1 · 05_subgroup_analysis/run_001**

At the common cutoff, XGBoost flagged **17 of 52 AKI cases with subarachnoid hemorrhage (32.7%)** and **61 of 79 with intracerebral hemorrhage (77.2%)**. The 95% bootstrap intervals were 20.4–44.7% and 67.9–86.6%, respectively. These are exploratory estimates for overlapping groups.

## Ten prespecified groups

The [Step 03 model](FINAL_EVALUATION_20261213.md) flagged 157 of 254 AKI cases in 390 held-out patients. The saved probabilities, labels and classifications at the original cutoff of `0.7019386887550354` were unchanged. The outcome is incident AKI after ICU hour 24 through hour 168 or earlier exit.

| Group | AKI / n | Prevalence | AP ↑ | AUROC ↑ | Brier ↓ | Sensitivity | Specificity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Under 65 | 109 / 189 | 57.7% | 0.7249 | 0.6766 | 0.2278 | 0.5321 | 0.7375 |
| 65 or older | 145 / 201 | 72.1% | 0.8847 | 0.7297 | 0.1771 | 0.6828 | 0.6607 |
| Male | 149 / 215 | 69.3% | 0.8520 | 0.7368 | 0.1815 | 0.7047 | 0.6667 |
| Female | 105 / 175 | 60.0% | 0.7636 | 0.6654 | 0.2264 | 0.4952 | 0.7429 |
| Documented CKD | 12 / 15 | 80.0% | 0.9866 | 0.9444 | 0.1216 | 0.8333 | 1.0000 |
| No prior CKD record | 242 / 375 | 64.5% | 0.8115 | 0.7064 | 0.2049 | 0.6074 | 0.6992 |
| TBI | 81 / 120 | 67.5% | 0.7767 | 0.6445 | 0.2140 | 0.4691 | 0.7436 |
| SAH | 52 / 100 | 52.0% | 0.7081 | 0.6454 | 0.2435 | 0.3269 | 0.8542 |
| ICH | 79 / 110 | 71.8% | 0.9132 | 0.8052 | 0.1581 | 0.7722 | 0.6774 |
| Ischemic stroke | 101 / 148 | 68.2% | 0.8320 | 0.6731 | 0.2010 | 0.7525 | 0.4894 |

AKI / n gives cases and group size. AP is average precision. The retrospective ABI flags represent traumatic brain injury (TBI), subarachnoid hemorrhage (SAH), intracerebral hemorrhage (ICH) and ischemic stroke.

**Small group warning** · Only three patients with documented CKD had no AKI. All three were below the cutoff. The bootstrap returned 100% specificity on every valid draw, so the interval cannot capture uncertainty about future non-cases. The other CKD group includes patients with no prior CKD record, which leaves true CKD status uncertain.

## Classification at the frozen cutoff

![Sensitivity and specificity across all ten subgroups](figures/subgroup_classification_20261213.png)

- **Age** · XGBoost flagged 58 of 109 AKI cases in patients under 65 and 99 of 145 in those aged 65 or older.
- **Recorded sex** · Sensitivity was 49.5% for female patients (52 of 105) and 70.5% for male patients (105 of 149). Specificity was higher for female patients (74.3% vs. 66.7%).
- **ABI** · Among the four flags, SAH had the lowest observed sensitivity and ischemic stroke had the lowest specificity (48.9%).

### Prevalence and classification rates with 95% bootstrap intervals

| Group | AKI prevalence | Sensitivity | Specificity |
| --- | --- | --- | --- |
| Under 65 | 57.7% (50.3%–64.6%) | 0.5321 (0.4327–0.6239) | 0.7375 (0.6428–0.8356) |
| 65 or older | 72.1% (66.2%–78.1%) | 0.6828 (0.6042–0.7571) | 0.6607 (0.5370–0.7843) |
| Male | 69.3% (63.3%–75.3%) | 0.7047 (0.6273–0.7762) | 0.6667 (0.5468–0.7797) |
| Female | 60.0% (52.6%–67.4%) | 0.4952 (0.3962–0.5888) | 0.7429 (0.6351–0.8413) |
| Documented CKD | 80.0% (60.0%–100.0%) | 0.8333 (0.6000–1.0000) | 1.0000 (1.0000–1.0000) |
| No prior CKD record | 64.5% (59.7%–69.1%) | 0.6074 (0.5466–0.6680) | 0.6992 (0.6176–0.7742) |
| TBI | 67.5% (59.2%–75.8%) | 0.4691 (0.3625–0.5833) | 0.7436 (0.6097–0.8837) |
| SAH | 52.0% (42.0%–62.0%) | 0.3269 (0.2037–0.4469) | 0.8542 (0.7447–0.9423) |
| ICH | 71.8% (63.6%–80.0%) | 0.7722 (0.6786–0.8659) | 0.6774 (0.5000–0.8438) |
| Ischemic stroke | 68.2% (60.8%–75.7%) | 0.7525 (0.6604–0.8316) | 0.4894 (0.3469–0.6304) |

## Discrimination and probability error

![Average precision, AUROC and Brier scores on separate zoomed axes](figures/subgroup_performance_20261213.png)

Among the ABI flags, ICH had the highest observed AUROC (0.8052) and lowest Brier score (0.1581). Compare AP alongside prevalence. AKI occurred in 71.8% of patients with the ICH flag and 52.0% with the SAH flag.

### Score estimates with 95% bootstrap intervals

| Group | Average precision ↑ | AUROC ↑ | Brier score ↓ |
| --- | --- | --- | --- |
| Under 65 | 0.7249 (0.6376–0.8196) | 0.6766 (0.5956–0.7530) | 0.2278 (0.1988–0.2569) |
| 65 or older | 0.8847 (0.8382–0.9271) | 0.7297 (0.6535–0.8011) | 0.1771 (0.1525–0.2024) |
| Male | 0.8520 (0.7872–0.9110) | 0.7368 (0.6628–0.8091) | 0.1815 (0.1556–0.2075) |
| Female | 0.7636 (0.6772–0.8396) | 0.6654 (0.5781–0.7408) | 0.2264 (0.1991–0.2561) |
| Documented CKD | 0.9866 (0.9327–1.0000) | 0.9444 (0.7692–1.0000) | 0.1216 (0.0650–0.1940) |
| No prior CKD record | 0.8115 (0.7554–0.8646) | 0.7064 (0.6534–0.7564) | 0.2049 (0.1856–0.2255) |
| TBI | 0.7767 (0.6836–0.8785) | 0.6445 (0.5430–0.7480) | 0.2140 (0.1817–0.2449) |
| SAH | 0.7081 (0.5818–0.8221) | 0.6454 (0.5345–0.7479) | 0.2435 (0.2094–0.2788) |
| ICH | 0.9132 (0.8533–0.9602) | 0.8052 (0.7143–0.8884) | 0.1581 (0.1258–0.1931) |
| Ischemic stroke | 0.8320 (0.7591–0.8934) | 0.6731 (0.5838–0.7565) | 0.2010 (0.1665–0.2370) |

## Membership and overlap

![Number of patients, cases and AKI prevalence in each subgroup](figures/subgroup_composition_20261213.png)

All 390 saved predictions linked to one unique patient each. There were zero missing values for age, recorded sex, prior CKD documentation and each of the four flags. The age split includes age 65 in the older group. Each of age, sex and CKD history accounts for all 390 patients and all 254 cases.

The ABI flags were excluded from the model predictors. Of the 390 patients, 284 had one selected flag, 94 had multiple and 12 had none. Those 12 still contribute to all three other dimensions. Adding the ABI rows would double-count patients.

## Verification and limits

- **Inputs** · The [runner](../abi_aki/training/subgroup_analysis.py) verified the Step 03 manifest, saved predictions, original classifications and cohort checksums. The private join used only the patient key and seven membership fields. The raw test partition and model file stayed closed. No new predictions, refits, recalibration or threshold changes occurred.
- **Intervals** · We drew 2,000 samples with replacement at the original size of each subgroup, seed 42. Each patient’s label, probability and flag stayed together. Bounds are the 2.5th and 97.5th percentiles of valid draws for each metric. AP and AUROC require both classes here. Sensitivity requires cases and specificity requires non-cases. In documented CKD, 62 draws lacked non-cases, leaving 1,938 draws for AP, AUROC and specificity. All remaining intervals used 2,000 draws.
- **Checks** · Six overall estimates matched Step 03. Independent calculations reproduced all 60 subgroup estimates, interval endpoints and draw counts. Only aggregates were saved for Step 05.
- **Limits** · Intervals condition on the fitted model and cutoff. They summarize each group separately. Overlap, group size and differing baseline risk limit comparisons. No formal group-difference tests were performed. The [hour-24 urine timing limitation](../docs/EXPORT_PREPROCESSING.md#decisions-and-differences-to-review) remains.

[Executed notebook](../notebooks/05_subgroup_analysis.ipynb) · [Run guide](../docs/MODEL_TRAINING_PLAN.md#subgroup-analysis) · [Prespecified groups](../configs/training/final_evaluation.json)
