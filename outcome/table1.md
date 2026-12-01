# Table 1. Patient characteristics before imputation, by incident AKI

Source: artifacts/mimic_v5_preprocessed_20261126. MIMIC-IV 2.2, schema v5; outcome: new KDIGO AKI in (24 h, min(ICU discharge, 168 h)]; criteria=creatinine_and_urine, baseline_requirement=observed_aki_only.

Continuous variables: mean ± SD (Welch t-test); categorical: n (%) with the patients who have a recorded value as denominator (chi-square test). Missing Data counts the whole analysed cohort before imputation. SMD = standardized mean difference (AKI − non-AKI). First-day variables were charted in ICU hours 0–24 and stored by hour 24. Treatment and history flags are 0 when no record exists. Race is grouped for display only.

| Feature | Category | Missing Data, n (%) | Non-AKI (n=766) | AKI (n=1224) | p-value |
|---|---|---|---|---|---|
| Number of patients | - | - | 766 | 1224 |  |
| **Demographics** | | | | | |
| Age, years | - | 0 (0.0%) | 60.63 ± 19.04 | 65.10 ± 17.68 | <0.001 |
| Gender | Male | 0 (0.0%) | 397 (51.8%) | 686 (56.0%) | 0.073 |
|  | Female |  | 369 (48.2%) | 538 (44.0%) |  |
| Race | White | 0 (0.0%) | 467 (61.0%) | 749 (61.2%) | 0.002 |
|  | Unknown/declined |  | 126 (16.4%) | 261 (21.3%) |  |
|  | Black |  | 63 (8.2%) | 104 (8.5%) |  |
|  | Other |  | 48 (6.3%) | 54 (4.4%) |  |
|  | Hispanic/Latino |  | 30 (3.9%) | 30 (2.5%) |  |
|  | Asian |  | 32 (4.2%) | 26 (2.1%) |  |
| First ICU unit | Surgical / trauma ICU | 0 (0.0%) | 601 (78.5%) | 713 (58.3%) | <0.001 |
|  | Neuro ICU / stepdown / intermediate |  | 93 (12.1%) | 321 (26.2%) |  |
|  | Cardiac ICU (CVICU / CCU) |  | 26 (3.4%) | 95 (7.8%) |  |
|  | Medical ICU |  | 32 (4.2%) | 73 (6.0%) |  |
|  | Mixed medical/surgical ICU |  | 14 (1.8%) | 22 (1.8%) |  |
| **ABI subtype (overlapping)** | | | | | |
| Traumatic brain injury | No (0) | 0 (0.0%) | 492 (64.2%) | 867 (70.8%) | 0.002 |
|  | Yes (1) |  | 274 (35.8%) | 357 (29.2%) |  |
| Epidural hemorrhage | No (0) | 0 (0.0%) | 755 (98.6%) | 1207 (98.6%) | 1.000 |
|  | Yes (1) |  | 11 (1.4%) | 17 (1.4%) |  |
| Subdural hemorrhage | No (0) | 0 (0.0%) | 596 (77.8%) | 1017 (83.1%) | 0.004 |
|  | Yes (1) |  | 170 (22.2%) | 207 (16.9%) |  |
| Subarachnoid hemorrhage | No (0) | 0 (0.0%) | 538 (70.2%) | 944 (77.1%) | <0.001 |
|  | Yes (1) |  | 228 (29.8%) | 280 (22.9%) |  |
| Intracerebral hemorrhage | No (0) | 0 (0.0%) | 586 (76.5%) | 868 (70.9%) | 0.007 |
|  | Yes (1) |  | 180 (23.5%) | 356 (29.1%) |  |
| Ischemic stroke | No (0) | 0 (0.0%) | 555 (72.5%) | 732 (59.8%) | <0.001 |
|  | Yes (1) |  | 211 (27.5%) | 492 (40.2%) |  |
| **Prior-admission history** | | | | | |
| Chronic kidney disease | No (0) | 0 (0.0%) | 752 (98.2%) | 1185 (96.8%) | 0.091 |
|  | Yes (1) |  | 14 (1.8%) | 39 (3.2%) |  |
| Diabetes | No (0) | 0 (0.0%) | 736 (96.1%) | 1167 (95.3%) | 0.501 |
|  | Yes (1) |  | 30 (3.9%) | 57 (4.7%) |  |
| Hypertension | No (0) | 0 (0.0%) | 691 (90.2%) | 1085 (88.6%) | 0.307 |
|  | Yes (1) |  | 75 (9.8%) | 139 (11.4%) |  |
| Hyperlipidemia | No (0) | 0 (0.0%) | 706 (92.2%) | 1123 (91.7%) | 0.803 |
|  | Yes (1) |  | 60 (7.8%) | 101 (8.3%) |  |
| Any prior hospital admission | No (0) | 0 (0.0%) | 650 (84.9%) | 1034 (84.5%) | 0.869 |
|  | Yes (1) |  | 116 (15.1%) | 190 (15.5%) |  |
| **Body size** | | | | | |
| Weight, kg (fixed weight for urine KDIGO) | - | 3 (0.2%) | 71.52 ± 16.34 | 79.55 ± 20.81 | <0.001 |
| **Neurological status, 0-24 h** | | | | | |
| GCS eye, minimum | - | 4 (0.2%) | 2.34 ± 1.18 | 2.19 ± 1.20 | 0.009 |
| GCS verbal, minimum | - | 3 (0.2%) | 2.63 ± 1.78 | 2.44 ± 1.74 | 0.023 |
| GCS motor, minimum | - | 3 (0.2%) | 4.61 ± 1.83 | 4.32 ± 1.94 | <0.001 |
| ICP monitored (any ICP value) | No (0) | 0 (0.0%) | 666 (86.9%) | 1092 (89.2%) | 0.143 |
|  | Yes (1) |  | 100 (13.1%) | 132 (10.8%) |  |
| **Vital signs, 0-24 h** | | | | | |
| Heart rate, mean (bpm) | - | 3 (0.2%) | 79.71 ± 14.66 | 82.35 ± 14.91 | <0.001 |
| Mean arterial pressure, minimum (mmHg) | - | 3 (0.2%) | 62.77 ± 13.70 | 63.83 ± 15.62 | 0.111 |
| Systolic BP, minimum (mmHg) | - | 3 (0.2%) | 99.69 ± 16.59 | 100.86 ± 17.93 | 0.139 |
| Respiratory rate, mean (/min) | - | 7 (0.4%) | 18.12 ± 3.01 | 18.95 ± 3.28 | <0.001 |
| SpO2, minimum (%) | - | 3 (0.2%) | 94.03 ± 3.85 | 93.15 ± 4.69 | <0.001 |
| Temperature, maximum (C) | - | 26 (1.3%) | 37.57 ± 0.63 | 37.62 ± 0.74 | 0.140 |
| **Laboratory, 0-24 h** | | | | | |
| Creatinine, last (mg/dL) | - | 28 (1.4%) | 0.86 ± 0.49 | 0.91 ± 0.43 | 0.033 |
| Creatinine, maximum (mg/dL) | - | 28 (1.4%) | 0.90 ± 0.57 | 0.95 ± 0.46 | 0.037 |
| BUN, last (mg/dL) | - | 32 (1.6%) | 15.56 ± 11.31 | 17.15 ± 11.59 | 0.003 |
| Sodium, maximum (mEq/L) | - | 25 (1.3%) | 140.35 ± 4.61 | 141.01 ± 4.85 | 0.002 |
| Potassium, last (mEq/L) | - | 27 (1.4%) | 3.92 ± 0.44 | 3.96 ± 0.51 | 0.098 |
| Bicarbonate, minimum (mEq/L) | - | 30 (1.5%) | 22.83 ± 3.30 | 22.51 ± 3.62 | 0.042 |
| Glucose, maximum (mg/dL) | - | 28 (1.4%) | 142.79 ± 59.03 | 149.65 ± 57.51 | 0.011 |
| Lactate, maximum (mmol/L) | - | 1210 (60.8%) | 2.33 ± 1.57 | 2.52 ± 1.76 | 0.111 |
| Hemoglobin, minimum (g/dL) | - | 43 (2.2%) | 11.47 ± 1.91 | 11.43 ± 2.22 | 0.672 |
| Platelets, minimum (K/uL) | - | 43 (2.2%) | 209.74 ± 91.01 | 200.13 ± 87.67 | 0.021 |
| WBC, maximum (K/uL) | - | 42 (2.1%) | 12.24 ± 9.81 | 12.47 ± 6.99 | 0.575 |
| **Fluids and urine, 0-24 h** | | | | | |
| Urine output recorded, mL | - | 112 (5.6%) | 2061.29 ± 1130.98 | 1958.12 ± 1424.38 | 0.081 |
| Hours covered by urine records | - | 0 (0.0%) | 18.59 ± 5.46 | 16.45 ± 7.45 | <0.001 |
| Urine rate over covered hours, mL/kg/h | - | 114 (5.7%) | 1.58 ± 0.77 | 1.43 ± 0.93 | <0.001 |
| Completed fluid input, mL | - | 0 (0.0%) | 3475.96 ± 2577.62 | 3343.67 ± 3404.86 | 0.326 |
| **Treatments, 0-24 h** | | | | | |
| Vasopressor | No (0) | 0 (0.0%) | 656 (85.6%) | 977 (79.8%) | 0.001 |
|  | Yes (1) |  | 110 (14.4%) | 247 (20.2%) |  |
| Invasive ventilation documented | No (0) | 0 (0.0%) | 643 (83.9%) | 1082 (88.4%) | 0.005 |
|  | Yes (1) |  | 123 (16.1%) | 142 (11.6%) |  |
| Mannitol | No (0) | 0 (0.0%) | 735 (96.0%) | 1153 (94.2%) | 0.105 |
|  | Yes (1) |  | 31 (4.0%) | 71 (5.8%) |  |
| Hypertonic saline | No (0) | 0 (0.0%) | 723 (94.4%) | 1124 (91.8%) | 0.039 |
|  | Yes (1) |  | 43 (5.6%) | 100 (8.2%) |  |
| **Baseline kidney ascertainment** | | | | | |
| Pre-ICU creatinine reference available | No (0) | 0 (0.0%) | 52 (6.8%) | 174 (14.2%) | <0.001 |
|  | Yes (1) |  | 714 (93.2%) | 1050 (85.8%) |  |
| Absence of AKI at hour 24 demonstrable | No (0) | 0 (0.0%) | 61 (8.0%) | 246 (20.1%) | <0.001 |
|  | Yes (1) |  | 705 (92.0%) | 978 (79.9%) |  |
