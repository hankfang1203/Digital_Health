# Can we benchmark the two 2017 ICU AKI scores?

**Feasibility review · 14 December 2026 · MIMIC-IV 3.1 · updated_v1**

**Use both publications to interpret our predictors. Keep them out of the numerical leaderboard for now.** Neither published model can be reproduced faithfully from the current export. We compared study definitions, extraction code and saved aggregate results. We computed no new patient scores and accessed no test records or predictions.

## Which of our five strongest predictors overlap?

The comparison uses [Step 06](INTERPRETATION_20261214.md) mean absolute SHAP for the frozen XGBoost fit. We chose the AKIpredictor **Day 1+ AKI-123** variant because it uses 24 hours of data and targets any stage of AKI. A direct match means the same predictor concept appears explicitly. It does not guarantee identical coding or measurement.

| Predictor | Mean absolute SHAP | UCSD–Mayo | AKIpredictor, any stage |
| --- | ---: | --- | --- |
| Admission weight | 0.2410 | Absent | Weight is explicit in the separate stage 2–3 model |
| Urine coverage in hours | 0.2154 | Absent | Uses urine volume and slope, which measure different things |
| Completed fluid volume | 0.1740 | Absent | Hemodynamic support and drug doses are different measures |
| Last GCS verbal score | 0.1381 | Absent | APACHE II includes neurologic assessment. Our single component cannot replace the full score |
| Age | 0.0885 | Considered during development, omitted from the final score | Direct match |

This gives **0 of 5** direct matches for UCSD–Mayo and **1 of 5** for Day 1+ AKI-123. Comparing explicit terms with global SHAP is descriptive. Published points, model inclusion and average SHAP magnitude measure different quantities. A predictor outside another model does not establish novelty or superiority.

## UCSD–Mayo · 10 binary terms

[Malhotra et al., 2017, Tables 2–3](https://academic.oup.com/ndt/article/32/5/814/3572458?searchresult=1) give a logistic model and a 0–21 point score. Screening occurred within 48 hours of ICU entry. The study used serum creatinine to detect AKI after enrollment. We would have to fix all information at hour 24 and retain our composite endpoint.

| Published term | Points | Closest available field or gap |
| --- | ---: | --- |
| Chronic kidney disease | 2 | Prior diagnosis flag, tied rank 120. No prior code leaves disease status uncertain |
| Chronic liver disease | 2 | No history flag in this export |
| Congestive heart failure | 2 | No history flag |
| Hypertension | 2 | Prior diagnosis flag, rank 113. Same documentation limitation |
| Atherosclerotic coronary vascular disease | 2 | No history flag. Hyperlipidemia is a different condition |
| Blood pH at or below 7.30 | 3 | No blood pH. Mean bicarbonate, rank 12, cannot supply this criterion |
| Nephrotoxic exposure | 3 | ICU inputs alone do not establish the required exposure history |
| Severe infection or sepsis | 2 | No equivalent flag with verified timing |
| Mechanical ventilation | 2 | First-day ventilation evidence, rank 96. Check status and timing at screening |
| Anemia | 1 | Minimum hemoglobin, rank 32, is a possible proxy. Hematocrit and matched screening values are unavailable |

Only four terms have even a close candidate in the model inputs. A four-term subtotal has a maximum of 7 points and drops 14 possible points. Coding the other terms as absent or applying the original cutoff to that subtotal would misrepresent the score.

## AKIpredictor · Day 1+ AKI-123

[Flechet et al., 2017](https://link.springer.com/article/10.1007/s00134-017-4678-3) developed several models. The [authors describe the random forests](https://healthmanagement.org/c/icu/issuearticle/the-akipredictor-an-online-calculator-to-predict-acute-kidney-injury) and the [supplement](https://static-content.springer.com/esm/art%3A10.1007%2Fs00134-017-4678-3/MediaObjects/134_2017_4678_MOESM1_ESM.docx) specifies the baseline creatinine rules, creatinine-based outcome and separate severe-AKI predictors. The [Day 1+ predictor list](https://www.crrtonline.com/conference/CRRT19_PresPDFs/A01%20KOYNER%20Who%20needs%20a%20biomarker%20assessment.pdf#page=29) accumulates the earlier inputs. The [prospective evaluation, Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC6697946/#Tab1) also describes the monitoring terms.

| Stage | Inputs and feasibility |
| --- | --- |
| Before ICU admission | Age is available. Prior diabetes documentation (rank 119) is incomplete as a disease history. Hospital admission type alone cannot reliably identify both ICU urgency and surgical category. Our lab export lacks the full three-month baseline creatinine window and matching fallback logic. |
| ICU admission | Timed glucose may be recoverable from events. First-day glucose summaries cannot substitute for it. Suspected sepsis and the exact category of mechanical or drug support at admission are missing. |
| First morning | Creatinine needs the right time point. The last 24-hour value (rank 72) can differ. APACHE II is unavailable. Maximum lactate and last bilirubin were candidates but had 62.84% and 64.47% missingness on development. Hours elapsed require the original assessment time, not future ICU length of stay. |
| First 24 hours | Recorded urine volume (rank 25) is close, subject to interval rules. Hourly urine slope and two MAP duration measures require event reconstruction. A binary vasopressor flag (rank 53) cannot supply the combined inotrope and vasopressor dose. |

The published variable list cannot reconstruct the fitted trees. A verified local model with its preprocessing and missing-data rules would be needed. Keep MIMIC records off external calculators.

## What can we report now?

Our endpoint is **new AKI after hour 24 through hour 168 or earlier exit**, using creatinine, urine output or renal replacement therapy. Both publications used creatinine-based outcomes. Their reported metrics provide literature context only. Applying a fully recovered model to our endpoint would test performance for this different task.

These are existing equal-weight means from the same five development folds. They are exploratory because development data guided selection.

| Existing comparator | AP | AUROC | Brier |
| --- | ---: | ---: | ---: |
| [Step 04 B · nine static predictors, XGBoost](FEATURE_ABLATION_20261213.md) | 0.7613 | 0.6242 | 0.2163 |
| [Step 02 · tuned logistic regression, Advanced](../notebooks/02_tuning_and_selection.ipynb) | 0.8263 | 0.7255 | 0.1951 |
| [Step 04 A · full XGBoost, trial 35](FEATURE_ABLATION_20261213.md) | 0.8317 | 0.7333 | 0.1934 |

If additional extraction becomes possible, prioritize UCSD–Mayo. Define the time window, each variable and missing-data rule before measuring performance. Use only development patients and compare against saved XGBoost out-of-fold predictions on the same eligible rows. Report coverage and paired fold AP and AUROC. A point sum alone does not supply probabilities for Brier scoring or calibration. A modified score needs its own name and explicit limitations.

**Local evidence** · [Prior history](../sql/01_cohort.sql) · [Chart events](../sql/02_chartevents.sql) · [Laboratory export](../sql/03_labevents.sql) · [ICU inputs](../sql/05_inputevents.sql) · [Predictors](../abi_aki/features.py) · [Outcome rules](../abi_aki/labels.py) · `03_final_evaluation/run_001/feature_metadata.json` · `06_interpretation/run_001/importance.csv`
