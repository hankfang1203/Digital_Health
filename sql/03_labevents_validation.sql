-- ==================================================
-- Query 03: Laboratory events validation and EDA
-- Dataset: MIMIC-IV v3.1 | GoogleSQL (BigQuery)
-- Run section 1 before extraction; sections 2-7 afterward.
-- Each SELECT statement is independently executable.
-- No permanent tables/views or patient-level outputs are created.
-- ==================================================

-- 1. Dictionary: verify all 12 fixed IDs and exact dynamic matches.
SELECT
    itemid, label, fluid, category,
    CASE
        WHEN label = 'Myoglobin' AND fluid = 'Blood'
            THEN 'Dynamic: myoglobin'
        WHEN label = 'Protein' AND fluid = 'Urine'
            THEN 'Dynamic: proteinuria'
        ELSE 'Fixed'
    END AS mapping_type
FROM `physionet-data.mimiciv_3_1_hosp.d_labitems`
WHERE itemid IN (50912, 51006, 50983, 50971, 50931, 50813,
                 51222, 51265, 51301, 50882, 50885, 50910)
   OR (label = 'Myoglobin' AND fluid = 'Blood')
   OR (label = 'Protein' AND fluid = 'Urine')
ORDER BY mapping_type, itemid;

-- 2. Master integrity: anomaly counts should be zero.
SELECT
    COUNT(*) AS total_observations,
    COUNT(DISTINCT le.labevent_id) AS unique_source_events,
    COUNT(*) - COUNT(DISTINCT le.labevent_id)
        AS duplicate_or_missing_event_ids,
    COUNT(DISTINCT le.subject_id) AS unique_subjects,
    COUNT(DISTINCT le.stay_id) AS unique_stays,
    COUNT(DISTINCT le.itemid) AS observed_itemids,
    COUNTIF(c.stay_id IS NULL) AS unmatched_stays,
    COUNTIF(le.subject_id IS DISTINCT FROM c.subject_id
         OR le.hadm_id IS DISTINCT FROM c.hadm_id)
        AS cohort_identifier_mismatches,
    COUNTIF(le.charttime IS NULL
         OR CAST(le.charttime AS DATETIME) < DATETIME_SUB(
                IF(le.itemid = 50912, LEAST(CAST(c.intime AS DATETIME), COALESCE(CAST(c.admittime AS DATETIME), CAST(c.intime AS DATETIME)), COALESCE(CAST(c.edregtime AS DATETIME), CAST(c.intime AS DATETIME))), CAST(c.intime AS DATETIME)), INTERVAL 7 DAY)
         OR CAST(le.charttime AS DATETIME) > LEAST(
                CAST(c.outtime AS DATETIME), CAST(c.horizon_end AS DATETIME)))
        AS invalid_time_bounds,
    COUNTIF(d.itemid IS NULL OR NOT COALESCE((
        le.itemid IN (50912, 51006, 50983, 50971, 50931, 50813,
                      51222, 51265, 51301, 50882, 50885, 50910)
        OR (d.label = 'Myoglobin' AND d.fluid = 'Blood')
        OR (d.label = 'Protein' AND d.fluid = 'Urine')
    ), FALSE)) AS unexpected_itemids
FROM `mimic-iv-data-515903.abi_aki_v31.labevents` AS le
LEFT JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` AS c USING (stay_id)
LEFT JOIN `physionet-data.mimiciv_3_1_hosp.d_labitems` AS d USING (itemid);

-- 3. Admission linkage: quantify observations retained by subject+time.
-- Patient counts across different rows can overlap.
WITH classified AS (
    SELECT le.*,
        CASE
            WHEN CAST(le.charttime AS DATETIME) < CAST(c.intime AS DATETIME)
                THEN '1. Pre-ICU'
            WHEN CAST(le.charttime AS DATETIME) <= CAST(c.prediction_time AS DATETIME)
                THEN '2. First day'
            ELSE '3. Follow-up'
        END AS time_window,
        CASE
            WHEN le.source_hadm_id IS NULL THEN 'Missing source hadm_id'
            WHEN le.source_hadm_id = le.hadm_id THEN 'Matching hadm_id'
            ELSE 'Different source hadm_id'
        END AS admission_linkage
    FROM `mimic-iv-data-515903.abi_aki_v31.labevents` AS le
    JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` AS c USING (stay_id)
)
SELECT time_window, admission_linkage,
    COUNT(*) AS observations,
    COUNT(DISTINCT stay_id) AS patients_with_observations,
    COUNTIF(itemid = 50912) AS creatinine_observations,
    COUNT(DISTINCT IF(itemid = 50912, stay_id, NULL)) AS patients_with_creatinine
FROM classified
GROUP BY time_window, admission_linkage
ORDER BY time_window, admission_linkage;

-- 4. Overall strict vs relaxed comparison without materializing variants.
-- These are raw first-day rows, before normalization or range checks.
WITH day1 AS (
    SELECT le.stay_id, le.storetime,
        CAST(c.prediction_time AS DATETIME) AS cutoff
    FROM `mimic-iv-data-515903.abi_aki_v31.labevents` AS le
    JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` AS c USING (stay_id)
    WHERE CAST(le.charttime AS DATETIME) BETWEEN
          CAST(c.intime AS DATETIME) AND CAST(c.prediction_time AS DATETIME)
), stats AS (
    SELECT COUNT(*) AS relaxed_observations,
        COUNTIF(storetime IS NOT NULL AND CAST(storetime AS DATETIME) <= cutoff)
            AS strict_observations,
        COUNTIF(storetime IS NULL) AS missing_storetime,
        COUNTIF(CAST(storetime AS DATETIME) > cutoff) AS late_storetime,
        COUNT(DISTINCT stay_id) AS relaxed_patients,
        COUNT(DISTINCT IF(storetime IS NOT NULL AND CAST(storetime AS DATETIME) <= cutoff,
                          stay_id, NULL)) AS strict_patients
    FROM day1
)
SELECT *,
    relaxed_observations - strict_observations AS removed_observations,
    ROUND(100 * (1 - SAFE_DIVIDE(strict_observations, relaxed_observations)), 2)
        AS observation_loss_pct,
    ROUND(100 * (1 - SAFE_DIVIDE(strict_patients, relaxed_patients)), 2)
        AS patient_coverage_loss_pct
FROM stats;

-- 5. Item-level coverage and strict/relaxed comparison.
-- strict_numeric_patients counts finite values, not fully normalized values.
WITH observations AS (
    SELECT le.*,
        CAST(le.charttime AS DATETIME) < CAST(c.intime AS DATETIME) AS is_pre_icu,
        CAST(le.charttime AS DATETIME) BETWEEN CAST(c.intime AS DATETIME)
            AND CAST(c.prediction_time AS DATETIME) AS is_day1,
        le.storetime IS NOT NULL AND CAST(le.storetime AS DATETIME)
            <= CAST(c.prediction_time AS DATETIME) AS available_by_landmark,
        le.storetime IS NOT NULL AND CAST(le.storetime AS DATETIME)
            > CAST(c.prediction_time AS DATETIME) AS stored_late
    FROM `mimic-iv-data-515903.abi_aki_v31.labevents` AS le
    JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` AS c USING (stay_id)
), stats AS (
    SELECT itemid,
        COUNT(*) AS master_observations,
        COUNT(DISTINCT stay_id) AS master_patients,
        COUNTIF(is_pre_icu) AS pre_icu_observations,
        COUNTIF(is_day1) AS relaxed_observations,
        COUNTIF(is_day1 AND available_by_landmark) AS strict_observations,
        COUNTIF(is_day1 AND storetime IS NULL) AS missing_storetime,
        COUNTIF(is_day1 AND stored_late) AS late_storetime,
        COUNT(DISTINCT IF(is_day1, stay_id, NULL)) AS relaxed_patients,
        COUNT(DISTINCT IF(is_day1 AND available_by_landmark AND valuenum IS NOT NULL
            AND NOT IS_NAN(valuenum) AND NOT IS_INF(valuenum), stay_id, NULL))
            AS strict_numeric_patients,
        COUNT(DISTINCT IF(is_day1 AND available_by_landmark, stay_id, NULL))
            AS strict_patients,
        COUNTIF(valuenum IS NULL) AS missing_valuenum
    FROM observations
    GROUP BY itemid
), cohort_size AS (
    SELECT COUNT(*) AS n FROM `mimic-iv-data-515903.abi_aki_v31.cohort`
)
SELECT s.itemid, d.label, d.fluid, s.* EXCEPT(itemid),
    ROUND(100 * (1 - SAFE_DIVIDE(strict_observations, relaxed_observations)), 2)
        AS observation_loss_pct,
    ROUND(100 * (1 - SAFE_DIVIDE(strict_patients, relaxed_patients)), 2)
        AS patient_coverage_loss_pct,
    ROUND(100 * SAFE_DIVIDE(strict_numeric_patients, c.n), 2)
        AS strict_numeric_coverage_pct
FROM stats AS s
LEFT JOIN `physionet-data.mimiciv_3_1_hosp.d_labitems` AS d USING (itemid)
CROSS JOIN cohort_size AS c
ORDER BY strict_numeric_coverage_pct DESC;

-- 6. Units and numeric validity. Summaries use finite values only.
-- Non-numeric urine protein stays in the master but is not a numeric feature.
WITH observations AS (
    SELECT le.*,
        IF(valuenum IS NOT NULL AND NOT IS_NAN(valuenum) AND NOT IS_INF(valuenum),
           valuenum, NULL) AS finite_value
    FROM `mimic-iv-data-515903.abi_aki_v31.labevents` AS le
)
SELECT le.itemid, d.label, d.fluid, le.valueuom,
    COUNT(*) AS observations,
    COUNTIF(finite_value IS NOT NULL) AS finite_numeric_observations,
    COUNT(DISTINCT le.stay_id) AS patients,
    MIN(finite_value) AS min_value,
    APPROX_QUANTILES(finite_value, 100)[SAFE_OFFSET(50)] AS median_value,
    MAX(finite_value) AS max_value
FROM observations AS le
LEFT JOIN `physionet-data.mimiciv_3_1_hosp.d_labitems` AS d USING (itemid)
GROUP BY le.itemid, d.label, d.fluid, le.valueuom
ORDER BY le.itemid, observations DESC;

-- 7. Creatinine observation adequacy (schema-v5 diagnostic only).
-- This mirrors the creatinine portion of labels.py, not final labels.
-- Retrospective charttime is used; no storetime filter applies.
WITH
-- A. Clinical follow-up ends at ICU/hospital discharge, death or hour 168.
bounds AS (
    SELECT stay_id,
        CAST(intime AS DATETIME) AS intime,
        CAST(prediction_time AS DATETIME) AS cutoff,
        CAST(horizon_end AS DATETIME) AS horizon_end,
        CAST(deathtime AS DATETIME) AS death_time,
        LEAST(CAST(outtime AS DATETIME), CAST(horizon_end AS DATETIME),
            COALESCE(CAST(dischtime AS DATETIME), CAST(horizon_end AS DATETIME)),
            COALESCE(CAST(deathtime AS DATETIME), CAST(horizon_end AS DATETIME)))
            AS followup_end,
        LEAST(CAST(intime AS DATETIME),
            COALESCE(CAST(admittime AS DATETIME), CAST(intime AS DATETIME)),
            COALESCE(CAST(edregtime AS DATETIME), CAST(intime AS DATETIME)))
            AS encounter_start
    FROM `mimic-iv-data-515903.abi_aki_v31.cohort`
),
-- B. Normalize serum creatinine to mg/dL; unsupported units are unusable.
normalized AS (
    SELECT le.stay_id, CAST(le.charttime AS DATETIME) AS charttime,
        CASE
            WHEN LOWER(TRIM(le.valueuom)) = 'mg/dl' THEN le.valuenum
            WHEN LOWER(TRIM(le.valueuom)) IN ('umol/l', 'µmol/l', 'μmol/l')
                THEN le.valuenum / 88.4
            ELSE NULL
        END AS creatinine
    FROM `mimic-iv-data-515903.abi_aki_v31.labevents` AS le
    JOIN bounds AS b USING (stay_id)
    WHERE le.itemid = 50912 AND CAST(le.charttime AS DATETIME) <= b.followup_end
),
-- C. Original open range (0, 40); same timestamp uses maximum value.
points AS (
    SELECT stay_id, charttime, MAX(creatinine) AS creatinine
    FROM normalized
    WHERE creatinine > 0 AND creatinine < 40
        AND NOT IS_NAN(creatinine) AND NOT IS_INF(creatinine)
    GROUP BY stay_id, charttime
),
-- D. Past-only minima. Microsecond offsets preserve exact time boundaries.
references AS (
    SELECT *,
        MIN(creatinine) OVER (
            PARTITION BY stay_id ORDER BY UNIX_MICROS(TIMESTAMP(charttime))
            RANGE BETWEEN 172800000000 PRECEDING AND 1 PRECEDING
        ) AS previous_min_48h,
        MIN(creatinine) OVER (
            PARTITION BY stay_id ORDER BY UNIX_MICROS(TIMESTAMP(charttime))
            RANGE BETWEEN 604800000000 PRECEDING AND 1 PRECEDING
        ) AS previous_min_7d
    FROM points
),
-- E. Any stage >= 1 evidence, not full stage classification.
assessed AS (
    SELECT *, previous_min_7d IS NOT NULL AS assessable,
        (COALESCE(creatinine >= previous_min_48h + 0.3 - 1e-9, FALSE)
         OR COALESCE(SAFE_DIVIDE(creatinine, previous_min_7d) >= 1.5, FALSE))
            AS creatinine_aki
    FROM references
),
-- F. Coverage per candidate stay, including stays with no usable creatinine.
coverage AS (
    SELECT b.stay_id,
        COUNTIF(a.charttime < b.intime) AS pre_icu_measurements,
        COUNTIF(a.charttime BETWEEN b.intime AND b.cutoff) AS day1_measurements,
        COUNTIF(a.charttime BETWEEN b.intime AND b.cutoff AND a.assessable)
            AS assessable_day1_measurements,
        COUNTIF(a.charttime > b.cutoff) AS followup_measurements,
        COUNTIF(a.charttime > b.cutoff AND a.assessable) AS assessable_followup_measurements,
        MAX(IF(a.charttime BETWEEN b.intime AND b.cutoff AND a.assessable,
               a.charttime, NULL)) AS last_assessable_day1,
        COUNTIF(a.charttime BETWEEN b.encounter_start AND b.cutoff AND a.creatinine_aki) > 0
            AS early_creatinine_aki,
        COUNTIF(a.charttime > b.cutoff AND a.creatinine_aki) > 0 AS outcome_creatinine_aki
    FROM bounds AS b LEFT JOIN assessed AS a USING (stay_id)
    GROUP BY b.stay_id
),
-- G. Match outcome_observation(): last assessable first-day point plus
--    all assessable post-landmark points. A single point fails max gap.
sampling_series AS (
    SELECT a.stay_id, a.charttime
    FROM assessed AS a JOIN bounds AS b USING (stay_id)
    JOIN coverage AS c USING (stay_id)
    WHERE a.assessable AND (a.charttime = c.last_assessable_day1 OR a.charttime > b.cutoff)
),
sampling_gaps AS (
    SELECT stay_id, charttime,
        DATETIME_DIFF(charttime, LAG(charttime) OVER (
            PARTITION BY stay_id ORDER BY charttime), MICROSECOND) / 3600000000.0
            AS gap_hours
    FROM sampling_series
),
sampling_summary AS (
    SELECT stay_id, MAX(gap_hours) AS max_gap_hours, MAX(charttime) AS last_measurement
    FROM sampling_gaps GROUP BY stay_id
),
-- H. Negative ascertainment thresholds: >=1 assessable follow-up point,
--    maximum gap <=36h, last point within 24h of clinical follow-up end.
stay_diagnostics AS (
    SELECT c.*,
        b.followup_end > b.cutoff AS reaches_landmark,
        (b.death_time IS NOT NULL AND b.death_time <= b.followup_end
            AND b.followup_end < b.horizon_end) AS death_before_horizon,
        COALESCE(s.max_gap_hours <= 36, FALSE) AS gap_adequate,
        COALESCE(DATETIME_DIFF(b.followup_end, s.last_measurement, MICROSECOND)
            / 3600000000.0 <= 24, FALSE) AS endpoint_adequate,
        (c.assessable_followup_measurements > 0
            AND COALESCE(s.max_gap_hours <= 36, FALSE)
            AND COALESCE(DATETIME_DIFF(b.followup_end, s.last_measurement, MICROSECOND)
                / 3600000000.0 <= 24, FALSE)) AS followup_creatinine_adequate
    FROM coverage AS c JOIN bounds AS b USING (stay_id)
    LEFT JOIN sampling_summary AS s USING (stay_id)
),
-- I. Nested diagnostic populations; do not interpret them as final labels.
diagnostic_groups AS (
    SELECT '1. All candidates' AS population, * FROM stay_diagnostics
    UNION ALL
    SELECT '2. Reaches landmark', * FROM stay_diagnostics WHERE reaches_landmark
    UNION ALL
    SELECT '3. No detected early creatinine AKI', * FROM stay_diagnostics
    WHERE reaches_landmark AND NOT early_creatinine_aki
    UNION ALL
    SELECT '4. Potential negative by creatinine only', * FROM stay_diagnostics
    WHERE reaches_landmark AND NOT early_creatinine_aki AND NOT outcome_creatinine_aki
        AND NOT death_before_horizon
)
-- J. Aggregate only. Failure reasons overlap; do not sum them.
SELECT population, COUNT(*) AS total_stays,
    COUNTIF(pre_icu_measurements > 0) AS has_pre_icu_creatinine,
    COUNTIF(pre_icu_measurements = 0 AND day1_measurements > 0) AS first_day_reference_only,
    COUNTIF(day1_measurements = 0) AS no_day1_creatinine,
    COUNTIF(assessable_day1_measurements > 0) AS assessable_day1,
    COUNTIF(followup_measurements > 0) AS has_followup_creatinine,
    COUNTIF(assessable_followup_measurements = 0) AS no_assessable_followup,
    COUNTIF(assessable_followup_measurements > 0 AND NOT gap_adequate) AS fails_sampling_gap,
    COUNTIF(assessable_followup_measurements > 0 AND NOT endpoint_adequate) AS fails_endpoint_freshness,
    COUNTIF(early_creatinine_aki) AS early_creatinine_aki_stays,
    COUNTIF(outcome_creatinine_aki) AS outcome_creatinine_aki_stays,
    COUNTIF(followup_creatinine_adequate) AS adequate_followup,
    COUNTIF(NOT followup_creatinine_adequate) AS inadequate_followup,
    ROUND(100 * SAFE_DIVIDE(COUNTIF(followup_creatinine_adequate), COUNT(*)), 2) AS adequacy_pct
FROM diagnostic_groups
GROUP BY population
ORDER BY population;

-- Original subset uses this lower bound for every item.
SELECT COUNT(*) AS expanded_rows,
 COUNTIF(CAST(le.charttime AS DATETIME) >= DATETIME_SUB(CAST(c.intime AS DATETIME), INTERVAL 7 DAY)) AS original_rows
FROM `mimic-iv-data-515903.abi_aki_v31.labevents` le JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` c USING (stay_id);
