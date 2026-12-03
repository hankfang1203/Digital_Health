-- Query 06 validation | MIMIC-IV v3.1 | GoogleSQL
-- Four independent SELECT statements. Run #1 before master extraction,
-- then #2-#4 after extraction. Results contain aggregate data only.

-- 1. Confirm the seven original item mappings (including absent IDs).
SELECT id AS expected_itemid, d.label, d.linksto, d.unitname,
       d.itemid IS NOT NULL AS found,
       IF(id = 225792, 'ventilation', 'active_rrt') AS project_concept
FROM UNNEST([225441,225802,225803,225805,225809,225955,225792]) AS id
LEFT JOIN `physionet-data.mimiciv_3_1_icu.d_items` AS d ON d.itemid = id
ORDER BY project_concept, expected_itemid;

-- 2. Master integrity, source row-count parity, raw timestamp/value EDA.
-- Missing end/store time, reversed interval and +infinity are diagnostics,
-- not additional extraction filters. No status filter in original code.
WITH source AS (
    SELECT p.*, c.subject_id AS cohort_subject_id, c.hadm_id AS cohort_hadm_id,
           CAST(c.intime AS DATETIME) AS icu_start,
           LEAST(CAST(c.outtime AS DATETIME), CAST(c.horizon_end AS DATETIME)) AS upper_bound
    FROM `physionet-data.mimiciv_3_1_icu.procedureevents` AS p
    JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` AS c USING (stay_id)
    WHERE p.itemid IN (225441,225802,225803,225805,225809,225955,225792)
), classified AS (
    SELECT *, COALESCE(CAST(starttime AS DATETIME) BETWEEN
        DATETIME_SUB(icu_start, INTERVAL 168 HOUR) AND upper_bound, FALSE) AS in_bounds,
        COALESCE(SAFE_CAST(value AS FLOAT64) > 0,FALSE) AS positive_value
    FROM source
), expected AS (
    SELECT COUNTIF(in_bounds AND positive_value) AS expected_source_rows,
           COUNTIF(starttime IS NULL) AS source_missing_starttime,
           COUNTIF(starttime IS NOT NULL AND NOT in_bounds) AS source_outside_bounds,
           COUNTIF(in_bounds AND NOT positive_value) AS source_nonpositive_or_invalid_value_in_bounds,
           COUNTIF(in_bounds AND positive_value AND (subject_id IS DISTINCT FROM cohort_subject_id
             OR hadm_id IS DISTINCT FROM cohort_hadm_id)) AS source_identifier_mismatches
    FROM classified
), actual AS (
    SELECT COUNT(*) AS observations,
        COUNT(DISTINCT p.stay_id) AS stays,
        COUNT(DISTINCT p.itemid) AS observed_itemids,
        COUNTIF(c.stay_id IS NULL) AS unmatched_stays,
        COUNTIF(p.starttime IS NULL OR CAST(p.starttime AS DATETIME) < DATETIME_SUB(CAST(c.intime AS DATETIME), INTERVAL 168 HOUR)
            OR CAST(p.starttime AS DATETIME) > LEAST(CAST(c.outtime AS DATETIME), CAST(c.horizon_end AS DATETIME))) AS invalid_start_bounds,
        COUNTIF(NOT COALESCE(SAFE_CAST(p.value AS FLOAT64)>0,FALSE)) AS invalid_value,
        COUNTIF(p.itemid IS NULL OR p.itemid NOT IN (225441,225802,225803,225805,225809,225955,225792)) AS unexpected_ids,
        COUNTIF(d.itemid IS NULL OR d.linksto IS DISTINCT FROM 'procedureevents') AS dictionary_mismatches,
        COUNTIF(IS_INF(SAFE_CAST(p.value AS FLOAT64))) AS infinite_value,
        COUNTIF(p.storetime IS NULL) AS missing_storetime,
        COUNTIF(p.endtime IS NULL) AS missing_endtime,
        COUNTIF(p.endtime < p.starttime) AS end_before_start,
        COUNTIF(CAST(p.starttime AS DATETIME) < CAST(c.intime AS DATETIME)) AS historical_rows,
        COUNTIF(CAST(p.starttime AS DATETIME) BETWEEN CAST(c.intime AS DATETIME) AND CAST(c.prediction_time AS DATETIME)) AS first_day_start_rows,
        COUNTIF(CAST(p.starttime AS DATETIME) > CAST(c.prediction_time AS DATETIME)) AS post_landmark_start_rows
    FROM `mimic-iv-data-515903.abi_aki_v31.procedureevents` AS p
    LEFT JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` AS c USING (stay_id)
    LEFT JOIN `physionet-data.mimiciv_3_1_icu.d_items` AS d USING (itemid)
)
SELECT actual.*, expected.*,
       observations-expected_source_rows AS source_row_count_difference,
       (SELECT COUNT(*) FROM `mimic-iv-data-515903.abi_aki_v31.cohort`)-stays AS candidates_without_procedure_rows
FROM actual CROSS JOIN expected;

-- 3. Ventilation: replicate original interval overlap, then apply storetime.
-- Inclusive boundaries. Endtime need not be <=24h. Missing endtime cannot
-- satisfy overlap. Reversed intervals are flagged but not silently removed:
-- features.py tests the two inequalities, not endtime >= starttime.
WITH vent AS (
    SELECT p.stay_id, CAST(p.starttime AS DATETIME) AS t_start,
           CAST(p.endtime AS DATETIME) AS t_end, CAST(p.storetime AS DATETIME) AS t_store,
           CAST(c.intime AS DATETIME) AS icu_start, CAST(c.prediction_time AS DATETIME) AS cutoff
    FROM `mimic-iv-data-515903.abi_aki_v31.procedureevents` AS p
    JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` AS c USING (stay_id)
    WHERE p.itemid = 225792
), flags AS (
    SELECT *, COALESCE(t_start <= cutoff AND t_end >= icu_start,FALSE) AS overlaps,
           COALESCE(t_store IS NOT NULL AND t_store <= cutoff,FALSE) AS available
    FROM vent
), counts AS (
    SELECT COUNT(*) AS master_ventilation_rows,
        COUNT(DISTINCT stay_id) AS master_ventilation_stays,
        COUNTIF(overlaps) AS relaxed_overlap_rows,
        COUNTIF(overlaps AND available) AS strict_overlap_rows,
        COUNTIF(overlaps AND t_store IS NULL) AS overlap_missing_storetime,
        COUNTIF(overlaps AND t_store > cutoff) AS overlap_late_storetime,
        COUNTIF(t_start <= cutoff AND t_end IS NULL) AS potential_overlap_missing_endtime,
        COUNTIF(overlaps AND t_end < t_start) AS overlap_reversed_intervals,
        COUNTIF(overlaps AND available AND t_end < t_start) AS strict_reversed_intervals,
        COUNTIF(overlaps AND available AND t_start < icu_start) AS strict_pre_icu_start_rows,
        COUNTIF(overlaps AND available AND t_end > cutoff) AS strict_ends_after_cutoff_rows,
        COUNT(DISTINCT IF(overlaps,stay_id,NULL)) AS relaxed_positive_stays,
        COUNT(DISTINCT IF(overlaps AND available,stay_id,NULL)) AS strict_positive_stays
    FROM flags
), cohort_n AS (
    SELECT COUNT(*) AS candidates FROM `mimic-iv-data-515903.abi_aki_v31.cohort`
)
SELECT counts.*, candidates,
       relaxed_overlap_rows-strict_overlap_rows AS unavailable_overlap_rows,
       ROUND(100*SAFE_DIVIDE(relaxed_overlap_rows-strict_overlap_rows,relaxed_overlap_rows),3) AS unavailable_overlap_row_pct,
       relaxed_positive_stays-strict_positive_stays AS stays_losing_positive_flag,
       candidates-strict_positive_stays AS strict_zero_flag_stays
FROM counts CROSS JOIN cohort_n;

-- 4. Active RRT: event-level and unique-stay evidence by item and overall.
-- Match labels.py current_encounter and follow-up; strict early RRT requires
-- storetime <=24h. Retrospective early/outcome evidence does not.
-- Restrict these diagnostic early/outcome counts to candidates alive/in ICU
-- after the landmark, as in the downstream eligibility procedure.
-- These are NOT final AKI cases or exclusions: other RRT sources and AKI
-- criteria may overlap, and a stay can have both early and outcome evidence.
WITH bounds AS (
    SELECT stay_id, CAST(prediction_time AS DATETIME) AS cutoff,
        LEAST(CAST(intime AS DATETIME),
              COALESCE(CAST(admittime AS DATETIME),CAST(intime AS DATETIME)),
              COALESCE(CAST(edregtime AS DATETIME),CAST(intime AS DATETIME))) AS encounter_start,
        LEAST(CAST(outtime AS DATETIME),CAST(horizon_end AS DATETIME),
              COALESCE(CAST(dischtime AS DATETIME),CAST(horizon_end AS DATETIME)),
              COALESCE(CAST(deathtime AS DATETIME),CAST(horizon_end AS DATETIME))) AS followup
    FROM `mimic-iv-data-515903.abi_aki_v31.cohort`
), rrt AS (
    SELECT p.stay_id,p.itemid,CAST(p.starttime AS DATETIME) AS t,
           CAST(p.storetime AS DATETIME) AS stored,b.* EXCEPT(stay_id)
    FROM `mimic-iv-data-515903.abi_aki_v31.procedureevents` AS p
    JOIN bounds AS b USING(stay_id)
    WHERE p.itemid IN (225441,225802,225803,225805,225809,225955)
), flags AS (
    SELECT *, followup > cutoff AND t >= encounter_start AND t <= cutoff AS early_retro,
        followup > cutoff AND t >= encounter_start AND t <= cutoff
            AND stored IS NOT NULL AND stored <= cutoff AS early_strict,
        followup > cutoff AND t >= encounter_start AND t > cutoff AND t <= followup AS outcome
    FROM rrt
), by_item AS (
    SELECT IF(GROUPING(itemid)=1,'ALL_RRT',CAST(itemid AS STRING)) AS item,
        COUNT(*) AS master_rows,COUNT(DISTINCT stay_id) AS master_stays,
        COUNTIF(t < encounter_start) AS before_current_encounter_rows,
        COUNTIF(t > followup) AS after_actual_followup_rows,
        COUNTIF(followup <= cutoff) AS not_in_icu_after_landmark_rows,
        COUNTIF(early_retro) AS retrospective_early_rows,
        COUNTIF(early_strict) AS strict_early_rows,
        COUNT(DISTINCT IF(early_retro,stay_id,NULL)) AS retrospective_early_stays,
        COUNT(DISTINCT IF(early_strict,stay_id,NULL)) AS strict_early_stays,
        COUNTIF(outcome) AS retrospective_outcome_rows,
        COUNT(DISTINCT IF(outcome,stay_id,NULL)) AS retrospective_outcome_stays,
        COUNTIF(outcome AND stored IS NULL) AS outcome_missing_storetime_rows,
        COUNTIF(outcome AND stored > followup) AS outcome_stored_after_followup_rows
    FROM flags GROUP BY GROUPING SETS ((itemid),())
)
SELECT *, retrospective_early_stays-strict_early_stays AS stays_with_early_evidence_only_late_or_missing_storetime,
       (SELECT COUNTIF(followup > cutoff) FROM bounds) AS candidates_alive_in_icu_after_landmark
FROM by_item
ORDER BY IF(item='ALL_RRT',0,1),item;
