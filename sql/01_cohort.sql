
-- 01_cohort.sql
-- Dataset: MIMIC-IV v3.1
-- Output: one row per candidate index ICU stay

WITH

-- ==================================================
-- A. Select the first ICU stay of every patient
-- ==================================================
-- If a patient has multiple ICU stay records, retain
-- only their earliest ICU stay in the entire database,
-- regardless of whether it is associated with ABI.

first_icu AS (
    SELECT *
    FROM `physionet-data.mimiciv_3_1_icu.icustays`

    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY subject_id
        ORDER BY intime, stay_id
    ) = 1
),

-- ==================================================
-- B. Retrieve demographics and select adults
-- ==================================================
-- Join patient-level demographics and hospital
-- admission information to each selected ICU stay.
-- Calculate age at ICU admission and retain only
-- patients strictly older than 18 years.

adults AS (
    SELECT
        s.subject_id,
        s.hadm_id,
        s.stay_id,
        s.intime,
        s.outtime,
        s.first_careunit,
        s.last_careunit,

        p.gender,
        p.anchor_age,
        p.anchor_year,
        p.dod,

        p.anchor_age
            + EXTRACT(YEAR FROM s.intime)
            - p.anchor_year AS age,

        a.race,
        a.admission_type,
        a.admittime,
        a.dischtime,
        a.deathtime,
        a.edregtime

    FROM first_icu AS s

    JOIN `physionet-data.mimiciv_3_1_hosp.patients` AS p
        USING (subject_id)

    JOIN `physionet-data.mimiciv_3_1_hosp.admissions` AS a
        USING (subject_id, hadm_id)

    WHERE p.anchor_age
              + EXTRACT(YEAR FROM s.intime)
              - p.anchor_year > 18
),

-- Normalize ICD codes by removing periods,
-- converting to uppercase, and trimming spaces.

diagnoses AS (
    SELECT
        subject_id,
        hadm_id,
        icd_version,
        UPPER(TRIM(REPLACE(icd_code, '.', ''))) AS code

    FROM `physionet-data.mimiciv_3_1_hosp.diagnoses_icd`
),

-- ==================================================
-- C. Construct admission-level ABI and ESRD flags
-- ==================================================
-- Examine all ICD-9 and ICD-10 diagnosis codes associated
-- with each hospital admission.
--
-- Acute brain injury (ABI) includes six potentially
-- overlapping subtypes:
--   1. Traumatic brain injury (TBI)
--   2. Epidural hemorrhage
--   3. Subdural hemorrhage
--   4. Subarachnoid hemorrhage
--   5. Intracerebral hemorrhage
--   6. Ischemic stroke
--
-- End-stage renal disease (ESRD) is identified using
-- ICD-9 code 5856 or ICD-10 code N186.
--
-- Each flag is set to 1 if at least one diagnosis
-- in the hospital admission satisfies its criteria.
-- These flags indicate admission-level diagnoses,
-- not necessarily diagnoses established at ICU admission.

diagnosis_flags AS (
    SELECT
        subject_id,
        hadm_id,

        -- Traumatic brain injury
        MAX(CASE WHEN
            (icd_version = 10 AND
             REGEXP_CONTAINS(code, r'^S06...A$'))

            OR (icd_version = 9 AND
                REGEXP_CONTAINS(code, r'^85[0-4]'))

            OR (icd_version = 9 AND
                REGEXP_CONTAINS(
                    code, r'^80[0134][12346789]'
                ))

            THEN 1 ELSE 0
        END) AS abi_tbi,

        -- Epidural hemorrhage
        MAX(CASE WHEN
            (icd_version = 10 AND
             REGEXP_CONTAINS(code, r'^(S064..A$|I621)'))

            OR (icd_version = 9 AND
                REGEXP_CONTAINS(code, r'^(8524|8525|4320)'))

            THEN 1 ELSE 0
        END) AS abi_epidural,

        -- Subdural hemorrhage
        MAX(CASE WHEN
            (icd_version = 10 AND
             REGEXP_CONTAINS(code, r'^(S065..A$|I6201)'))

            OR (icd_version = 9 AND
                REGEXP_CONTAINS(code, r'^(8522|8523|4321)'))

            THEN 1 ELSE 0
        END) AS abi_subdural,

        -- Subarachnoid hemorrhage
        MAX(CASE WHEN
            (icd_version = 10 AND
             REGEXP_CONTAINS(code, r'^(S066..A$|I60)'))

            OR (icd_version = 9 AND
                REGEXP_CONTAINS(code, r'^(430|8520|8521)'))

            THEN 1 ELSE 0
        END) AS abi_subarachnoid,

        -- Intracerebral hemorrhage
        MAX(CASE WHEN
            (icd_version = 10 AND
             REGEXP_CONTAINS(code, r'^(S063[456].A$|I61)'))

            OR (icd_version = 9 AND
                STARTS_WITH(code, '431'))

            THEN 1 ELSE 0
        END) AS abi_intracerebral,

        -- Ischemic stroke
        MAX(CASE WHEN
            (icd_version = 10 AND
             STARTS_WITH(code, 'I63'))

            OR (icd_version = 9 AND
                REGEXP_CONTAINS(code, r'^43[34].1$'))

            THEN 1 ELSE 0
        END) AS abi_ischemic_stroke,

        -- ESRD in current hospital admission
        MAX(CASE WHEN
            (icd_version = 10 AND
             STARTS_WITH(code, 'N186'))

            OR (icd_version = 9 AND
                STARTS_WITH(code, '5856'))

            THEN 1 ELSE 0
        END) AS current_esrd

    FROM diagnoses

    GROUP BY subject_id, hadm_id
),

-- Retain patients whose selected ICU stay belongs to
-- a hospital admission with at least one qualifying
-- ABI diagnosis. Multiple ABI subtypes may coexist.

abi_candidates AS (
    SELECT
        a.*,
        d.* EXCEPT(subject_id, hadm_id)

    FROM adults AS a

    JOIN diagnosis_flags AS d
        USING (subject_id, hadm_id)

    WHERE
        d.abi_tbi
        + d.abi_epidural
        + d.abi_subdural
        + d.abi_subarachnoid
        + d.abi_intracerebral
        + d.abi_ischemic_stroke > 0
),

-- ==================================================
-- D. Exclude current-admission ESRD
-- ==================================================
-- Exclude patients with documented ESRD during the
-- hospital admission associated with their index ICU
-- stay, since detecting new AKI in these patients
-- has a different clinical meaning.
--
-- Dialysis during the current admission alone is not
-- an exclusion criterion, as it may be a consequence
-- of newly developed AKI.

no_current_esrd AS (
    SELECT *
    FROM abi_candidates
    WHERE current_esrd = 0
),

-- ==================================================
-- E. Retrieve prior-admission diagnoses
-- ==================================================
-- Retrieve diagnoses from previous hospital admissions
-- that ended before the current hospital admission.
--
-- These diagnoses serve two purposes:
--   1. Identify historical ESRD or dialysis dependence
--      for further patient exclusion.
--   2. Construct historical comorbidity features:
--      CKD, diabetes, hypertension and hyperlipidemia.
--
-- Restricting diagnoses to prior completed admissions
-- prevents the use of diagnoses that may only become
-- known during or after the current ICU stay. Ａlso
-- exclude ICU stays with missing admission/discharge
-- timestamps or non-positive durations

prior_diagnoses AS (
    SELECT
        c.stay_id,
        d.icd_version,
        d.code

    FROM no_current_esrd AS c

    JOIN `physionet-data.mimiciv_3_1_hosp.admissions` AS a
        ON c.subject_id = a.subject_id

       -- Only previously discharged admissions
       AND a.dischtime < c.admittime

    JOIN diagnoses AS d
        ON a.subject_id = d.subject_id
       AND a.hadm_id = d.hadm_id
),

-- Aggregate historical diagnoses into binary flags,
-- producing one row per index ICU stay.
--
-- A flag of 1 indicates a documented qualifying
-- diagnosis, while 0 indicates no such diagnosis
-- was found in the available historical records.

prior_history AS (
    SELECT
        stay_id,

        -- Availability of prior admission diagnoses
        1 AS has_prior_admission,

        -- Prior ESRD or dialysis dependence
        MAX(CASE WHEN
            (icd_version = 10 AND
             REGEXP_CONTAINS(code, r'^(N186|Z992)'))

            OR (icd_version = 9 AND
                REGEXP_CONTAINS(code, r'^(5856|V451)'))

            THEN 1 ELSE 0
        END) AS prior_dialysis,

        -- Chronic kidney disease
        MAX(CASE WHEN
            (icd_version = 10 AND
             STARTS_WITH(code, 'N18'))

            OR (icd_version = 9 AND
                STARTS_WITH(code, '585'))

            THEN 1 ELSE 0
        END) AS history_ckd,

        -- Diabetes mellitus
        MAX(CASE WHEN
            (icd_version = 10 AND
             REGEXP_CONTAINS(code, r'^E1[013]'))

            OR (icd_version = 9 AND
                STARTS_WITH(code, '250'))

            THEN 1 ELSE 0
        END) AS history_diabetes,

        -- Hypertension
        MAX(CASE WHEN
            (icd_version = 10 AND
             REGEXP_CONTAINS(code, r'^I1[01235]'))

            OR (icd_version = 9 AND
                REGEXP_CONTAINS(code, r'^40[1-5]'))

            THEN 1 ELSE 0
        END) AS history_hypertension,

        -- Hyperlipidemia
        MAX(CASE WHEN
            (icd_version = 10 AND
             STARTS_WITH(code, 'E78'))

            OR (icd_version = 9 AND
                STARTS_WITH(code, '272'))

            THEN 1 ELSE 0
        END) AS history_hyperlipidemia

    FROM prior_diagnoses

    GROUP BY stay_id
),

-- ==================================================
-- F. Construct the final candidate cohort
-- ==================================================
-- Combine the selected ICU stays with their historical
-- comorbidity flags and exclude patients with documented
-- ESRD or dialysis dependence in prior admissions.
--
-- Retain patients without available historical diagnosis
-- records, setting their historical flags to 0.
--
-- Define two time boundaries for subsequent extraction:
--   prediction_time: ICU admission + 24 hours
--   horizon_end:     ICU admission + 168 hours
--
-- The resulting table is the candidate cohort, not the
-- final supervised learning cohort. AKI-related exclusions,
-- censoring, and observation-adequacy checks will be
-- performed during Python preprocessing.

final_cohort AS (
    SELECT
        c.*,

        COALESCE(h.has_prior_admission, 0)
            AS has_prior_admission,

        COALESCE(h.history_ckd, 0)
            AS history_ckd,

        COALESCE(h.history_diabetes, 0)
            AS history_diabetes,

        COALESCE(h.history_hypertension, 0)
            AS history_hypertension,

        COALESCE(h.history_hyperlipidemia, 0)
            AS history_hyperlipidemia,

        -- Prediction landmark (end of observation window)
        DATETIME_ADD(
            CAST(c.intime AS DATETIME),
            INTERVAL 24 HOUR
        ) AS prediction_time,

        -- Maximum outcome horizon
        DATETIME_ADD(
            CAST(c.intime AS DATETIME),
            INTERVAL 168 HOUR
        ) AS horizon_end

    FROM no_current_esrd AS c

    LEFT JOIN prior_history AS h
        USING (stay_id)

    -- Exclude historical ESRD/dialysis dependence
    WHERE COALESCE(h.prior_dialysis, 0) = 0

    -- Exclude missing or invalid ICU intervals
    AND c.intime IS NOT NULL
    AND c.outtime IS NOT NULL
    AND c.outtime > c.intime
)

-- ==================================================
-- Output
-- ==================================================
-- Return one row per candidate patient, corresponding
-- to their selected first ICU stay. This table will
-- serve as the reference for all six subsequent
-- clinical event extraction queries.

SELECT *
FROM final_cohort
ORDER BY subject_id;

-- SELECT
--     1 AS step,
--     'All ICU stays' AS stage,
--     COUNT(*) AS n
-- FROM `physionet-data.mimiciv_v3_1_icu.icustays`

-- UNION ALL

-- SELECT
--     2,
--     'First ICU stay per patient',
--     COUNT(*)
-- FROM first_icu

-- UNION ALL

-- SELECT
--     3,
--     'Adults (>18 years)',
--     COUNT(*)
-- FROM adults

-- UNION ALL

-- SELECT
--     4,
--     'Acute ABI',
--     COUNT(*)
-- FROM abi_candidates

-- UNION ALL

-- SELECT
--     5,
--     'After current ESRD exclusion',
--     COUNT(*)
-- FROM no_current_esrd

-- UNION ALL

-- SELECT
--     6,
--     'After prior dialysis exclusion',
--     COUNT(*)
-- FROM no_current_esrd AS c
-- LEFT JOIN prior_history AS h USING (stay_id)
-- WHERE COALESCE(h.prior_dialysis, 0) = 0

-- UNION ALL

-- SELECT
--     7,
--     'After ICU timestamp validation',
--     COUNT(*)
-- FROM final_cohort

-- ORDER BY step;