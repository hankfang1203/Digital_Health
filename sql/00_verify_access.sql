SELECT
    COUNT(*) AS total_icu_stays,
    COUNT(DISTINCT stay_id) AS unique_icu_stays,
    COUNT(DISTINCT subject_id) AS unique_patients,
    COUNT(DISTINCT hadm_id) AS unique_admissions
FROM `physionet-data.mimiciv_3_1_icu.icustays`;