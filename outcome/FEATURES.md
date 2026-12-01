# Feature sets used by the ABI→AKI models

Source: `artifacts/mimic_v5_preprocessed_20261126` (features) and `artifacts/runs_20261126/primary_v5` (training). Missing % is in the analysed cohort (n=1990).

## Summary

| Set | Candidate features | Retained after training-fold filtering (>20% missing dropped) |
|---|---:|---:|
| Baseline | 9 | 9 |
| Advanced = Baseline + first-day dynamics | 178 (9 + 169) | 121 |

Every Advanced dynamic value must be charted in ICU hours 0–24 **and** stored (`storetime`) by hour 24. Numeric features are clipped at the training 1st/99th percentiles, median-imputed with a missing-indicator column, and standardized; `gender` and `race` are one-hot encoded. All of this is fitted inside each training fold.

## 1. Baseline (static, known at admission)

| Feature | Meaning | Source |
|---|---|---|
| `age` | Age at index ICU admission (years) | patients.anchor_age + ICU year − anchor_year |
| `gender` | Sex (categorical, one-hot) | patients.gender |
| `race` | Race as recorded at the index admission (categorical, one-hot over raw categories) | admissions.race |
| `admission_weight_kg` | Body weight at admission (kg): latest within 14 days before ICU, else first ICU weight; must be stored by hour 24 | chartevents 226512/224639 (incl. pre-ICU) + OMR 'Weight (Lbs)' |
| `history_ckd` | Chronic kidney disease in a PRIOR admission (1/0) | diagnoses_icd ICD-9 585* / ICD-10 N18* |
| `history_diabetes` | Diabetes in a PRIOR admission (1/0) | ICD-9 250* / ICD-10 E10, E11, E13 |
| `history_hypertension` | Hypertension in a PRIOR admission (1/0) | ICD-9 401–405 / ICD-10 I10–I13, I15 |
| `history_hyperlipidemia` | Hyperlipidemia in a PRIOR admission (1/0) | ICD-9 272* / ICD-10 E78* |
| `has_prior_admission` | Any hospital admission discharged before this admission (1/0); tells the model whether 0 history means 'no record' | admissions |

Not in Baseline on purpose: ABI subtype flags and current-admission diagnoses (discharge ICD codes are not known at hour 24), admission height (ICU height is Advanced but ~99% missing).

## 2. Advanced = Baseline + the following first-day (0–24 h) dynamic features

### 2a. Numeric time series: 27 concepts × 6 statistics = 162 features

Statistics per concept: `mean` (mean), `min` (minimum), `max` (maximum), `last` (last value), `std` (population SD), `slope` (linear slope per hour). `std` needs ≥1 value, `slope` ≥2 distinct times.

| Concept | Source item IDs | Valid range kept | Missing % (mean) | Statistics retained in training |
|---|---|---|---:|---|
| `bicarbonate` | labevents 50882 | — | 1.5 | mean, min, max, last, std |
| `bilirubin` | labevents 50885 | — | 69.2 | **none (all dropped)** |
| `bun` | labevents 51006 | — | 1.6 | mean, min, max, last, std |
| `ck` | labevents 50910 | — | 67.7 | **none (all dropped)** |
| `creatinine` | labevents 50912 | 0–40 | 1.4 | mean, min, max, last, std |
| `dbp` | chartevents 220051, 220180, 225310 | 0–300 | 0.2 | mean, min, max, last, std, slope |
| `gcs_eye` | chartevents 220739 | 0–4.01 | 0.2 | mean, min, max, last, std, slope |
| `gcs_motor` | chartevents 223901 | 0–6.01 | 0.2 | mean, min, max, last, std, slope |
| `gcs_verbal` | chartevents 223900 | 0–5.01 | 0.2 | mean, min, max, last, std, slope |
| `glucose` | labevents 50931 | — | 1.4 | mean, min, max, last, std |
| `heart_rate` | chartevents 220045 | 0–300 | 0.2 | mean, min, max, last, std, slope |
| `height` | chartevents 226707, 226730 | 80–250 | 99.3 | **none (all dropped)** |
| `hemoglobin` | labevents 51222 | — | 2.2 | mean, min, max, last, std |
| `icp` | chartevents 220765 | -5–100 | 88.3 | **none (all dropped)** |
| `lactate` | labevents 50813 | — | 60.8 | **none (all dropped)** |
| `map` | chartevents 220052, 220181, 225312 | 0–300 | 0.2 | mean, min, max, last, std, slope |
| `myoglobin` | labevents 51695 | — | 100.0 | **none (all dropped)** |
| `platelets` | labevents 51265 | — | 2.2 | mean, min, max, last, std |
| `potassium` | labevents 50971 | — | 1.4 | mean, min, max, last, std |
| `proteinuria` | labevents 51492, 51992 | — | 92.5 | **none (all dropped)** |
| `resp_rate` | chartevents 220210, 224690 | 0–70 | 0.4 | mean, min, max, last, std, slope |
| `sbp` | chartevents 220050, 220179, 225309 | 0–400 | 0.2 | mean, min, max, last, std, slope |
| `sodium` | labevents 50983 | — | 1.3 | mean, min, max, last, std |
| `spo2` | chartevents 220277 | 0–100.01 | 0.2 | mean, min, max, last, std, slope |
| `temperature` | chartevents 223761, 223762 | 10–50 | 1.3 | mean, min, max, last, std, slope |
| `wbc` | labevents 51301 | — | 2.1 | mean, min, max, last, std |
| `weight` | chartevents 224639, 226512 | 20–350 | 64.4 | **none (all dropped)** |

### 2b. Urine, fluids and treatments (7 features)

| Feature | Meaning | Source | Missing % | Retained |
|---|---|---|---:|---|
| `urine_ml` | Total urine output in recorded intervals within 0–24 h (mL; GU irrigant subtracted) | outputevents (MIT-LCP urine items) | 5.6 | yes |
| `urine_covered_hours` | Hours of 0–24 h covered by valid urine intervals (≤6 h each, first record anchors) | outputevents | 0.0 | yes |
| `fluid_completed_ml` | Volume (mL) of inputs started ≥ICU admission and ENDED by hour 24 (not total ongoing infusion volume) | inputevents | 0.0 | yes |
| `vasopressor_use` | Any norepinephrine/epinephrine/phenylephrine/vasopressin/dopamine started 0–24 h (1/0) | inputevents (d_items label match) | 0.0 | yes |
| `ventilation_documented` | Invasive ventilation procedure overlapping 0–24 h (1/0) | procedureevents itemid 225792 | 0.0 | yes |
| `mannitol_use` | Mannitol started 0–24 h (1/0) | inputevents (d_items label match) | 0.0 | yes |
| `hypertonic_saline_use` | 3% / 7.5% / 23.4% saline started 0–24 h (1/0) | inputevents (d_items label match) | 0.0 | yes |

Medication item IDs matched from `d_items`: mannitol: 220988, 220989, 220990, 220991, 220992, 227531; hypertonic_saline: 220959, 220962, 220963, 225161, 228341; vasopressor: 221289, 221662, 221749, 221906, 222315, 229617, 229630, 229631, 229632, 229789.

## 3. Advanced features dropped by the >20% training-missingness rule

`bicarbonate_slope` (50%), `bilirubin_mean` (69%), `bilirubin_min` (69%), `bilirubin_max` (69%), `bilirubin_last` (69%), `bilirubin_std` (69%), `bilirubin_slope` (95%), `bun_slope` (49%), `ck_mean` (68%), `ck_min` (68%), `ck_max` (68%), `ck_last` (68%), `ck_std` (68%), `ck_slope` (86%), `creatinine_slope` (49%), `glucose_slope` (51%), `height_mean` (99%), `height_min` (99%), `height_max` (99%), `height_last` (99%), `height_std` (99%), `height_slope` (100%), `hemoglobin_slope` (55%), `icp_mean` (88%), `icp_min` (88%), `icp_max` (88%), `icp_last` (88%), `icp_std` (88%), `icp_slope` (88%), `lactate_mean` (61%), `lactate_min` (61%), `lactate_max` (61%), `lactate_last` (61%), `lactate_std` (61%), `lactate_slope` (77%), `myoglobin_mean` (100%), `myoglobin_min` (100%), `myoglobin_max` (100%), `myoglobin_last` (100%), `myoglobin_std` (100%), `myoglobin_slope` (100%), `platelets_slope` (54%), `potassium_slope` (46%), `proteinuria_mean` (92%), `proteinuria_min` (92%), `proteinuria_max` (92%), `proteinuria_last` (92%), `proteinuria_std` (92%), `proteinuria_slope` (100%), `sodium_slope` (44%), `wbc_slope` (55%), `weight_mean` (64%), `weight_min` (64%), `weight_max` (64%), `weight_last` (64%), `weight_std` (64%), `weight_slope` (96%)
