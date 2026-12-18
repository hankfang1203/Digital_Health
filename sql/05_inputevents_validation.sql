-- Query 05: Essential validation | MIMIC-IV v3.1 | GoogleSQL
-- Four independent aggregate/metadata SELECTs. No temporary tables.
-- Run section 1 before extraction, sections 2-4 afterward.

-- 1. Verify dynamic medication mappings and the two fixed CRRT IDs.
-- Same regexes and last-match precedence as events.py. Dictionary-wide
-- matches are intentional; inspect linksto to identify non-input matches.
WITH mapped AS (
  SELECT itemid,label,linksto,unitname,
    CASE
      WHEN REGEXP_CONTAINS(label,r'(?i)^(?:norepinephrine|epinephrine|phenylephrine|vasopressin|dopamine)(?:\b|$)') THEN 'vasopressor'
      WHEN REGEXP_CONTAINS(label,r'(?i)(?:sodium chloride|saline|NaCl).*(?:3%|7\.5%|23\.4%)|(?:3%|7\.5%|23\.4%).*(?:sodium chloride|saline|NaCl)') THEN 'hypertonic_saline'
      WHEN REGEXP_CONTAINS(label,r'(?i)^mannitol(?:\b|$)') THEN 'mannitol'
    END AS medication
  FROM `physionet-data.mimiciv_3_1_icu.d_items`
)
SELECT itemid,label,linksto,unitname,medication,
       itemid IN (227536,227525) AS rrt_input
FROM mapped WHERE medication IS NOT NULL OR itemid IN (227536,227525)
ORDER BY medication,itemid;

-- 2. Master integrity and source row-count parity.
-- Non-mL amounts, missing storage/end times, and NULL status are EDA,
-- not extraction violations. Preserve them for exposure and RRT logic.
WITH expected AS (
  SELECT COUNT(*) AS n
  FROM `physionet-data.mimiciv_3_1_icu.inputevents` i
  JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` c USING(stay_id)
  WHERE CAST(i.starttime AS DATETIME) BETWEEN
    DATETIME_SUB(CAST(c.intime AS DATETIME),INTERVAL 168 HOUR)
    AND LEAST(CAST(c.outtime AS DATETIME),CAST(c.horizon_end AS DATETIME))
    AND SAFE_CAST(i.amount AS FLOAT64)>0
    AND i.statusdescription IS DISTINCT FROM 'Rewritten'
), actual AS (
  SELECT COUNT(*) AS observations,COUNT(DISTINCT i.stay_id) AS stays,
    COUNT(DISTINCT i.subject_id) AS subjects,COUNT(DISTINCT i.itemid) AS observed_itemids,
    COUNTIF(c.stay_id IS NULL) AS unmatched_stays,
    COUNTIF(i.subject_id IS DISTINCT FROM c.subject_id OR i.hadm_id IS DISTINCT FROM c.hadm_id) AS identifier_mismatches,
    COUNTIF(i.starttime IS NULL OR CAST(i.starttime AS DATETIME)<DATETIME_SUB(CAST(c.intime AS DATETIME),INTERVAL 168 HOUR)
      OR CAST(i.starttime AS DATETIME)>LEAST(CAST(c.outtime AS DATETIME),CAST(c.horizon_end AS DATETIME))) AS invalid_start_bounds,
    COUNTIF(NOT COALESCE(SAFE_CAST(i.amount AS FLOAT64)>0,FALSE)) AS invalid_amount,
    COUNTIF(i.statusdescription='Rewritten') AS rewritten_rows,
    COUNTIF(i.itemid IS NULL OR d.itemid IS NULL OR d.linksto IS DISTINCT FROM 'inputevents') AS unexpected_dictionary_rows,
    COUNTIF(IS_INF(SAFE_CAST(i.amount AS FLOAT64))) AS infinite_amount,
    COUNTIF(i.statusdescription IS NULL) AS missing_status,
    COUNTIF(i.storetime IS NULL) AS missing_storetime,
    COUNTIF(i.endtime IS NULL) AS missing_endtime,
    COUNTIF(i.endtime<i.starttime) AS end_before_start,
    COUNTIF(i.amountuom IS NULL OR LOWER(i.amountuom)!='ml') AS non_ml_or_missing_unit,
    COUNTIF(CAST(i.starttime AS DATETIME)<CAST(c.intime AS DATETIME)) AS historical_rows,
    COUNTIF(CAST(i.starttime AS DATETIME)>CAST(c.prediction_time AS DATETIME)) AS post_landmark_rows
  FROM `mimic-iv-data-515903.abi_aki_v31.inputevents` i
  LEFT JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` c USING(stay_id)
  LEFT JOIN `physionet-data.mimiciv_3_1_icu.d_items` d USING(itemid)
)
SELECT actual.*,expected.n AS expected_source_rows,
  observations-expected.n AS source_row_count_difference,
  (SELECT COUNT(*) FROM `mimic-iv-data-515903.abi_aki_v31.cohort`)-stays AS candidates_without_input_rows
FROM actual CROSS JOIN expected;

-- 3. First-day strict vs relaxed availability and completed-fluid feature.
-- Both modes require starttime in [0,24h]. Only strict requires storetime.
-- Fluid volume additionally requires endtime <= cutoff and lower(amountuom)='ml'.
-- Sum all qualifying mL amounts, not only named fluid item IDs. No prorating.
WITH day1 AS (
  SELECT i.stay_id, SAFE_CAST(i.amount AS FLOAT64) AS amount,
    COALESCE(CAST(i.storetime AS DATETIME)<=CAST(c.prediction_time AS DATETIME),FALSE) AS known,
    COALESCE(CAST(i.endtime AS DATETIME)<=CAST(c.prediction_time AS DATETIME)
      AND LOWER(i.amountuom)='ml',FALSE) AS completed_ml,
    i.storetime IS NULL AS missing_storetime,
    CAST(i.storetime AS DATETIME)>CAST(c.prediction_time AS DATETIME) AS late_storetime,
    CAST(i.endtime AS DATETIME)>CAST(c.prediction_time AS DATETIME) AND LOWER(i.amountuom)='ml' AS ongoing_ml
  FROM `mimic-iv-data-515903.abi_aki_v31.inputevents` i
  JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` c USING(stay_id)
  WHERE CAST(i.starttime AS DATETIME) BETWEEN CAST(c.intime AS DATETIME) AND CAST(c.prediction_time AS DATETIME)
), totals AS (
  SELECT COUNT(*) AS relaxed_rows,COUNTIF(known) AS strict_rows,
    ROUND(100*SAFE_DIVIDE(COUNTIF(NOT known),COUNT(*)),3) AS unavailable_pct,
    COUNTIF(missing_storetime) AS missing_storetime,COUNTIF(late_storetime) AS late_storetime,
    COUNT(DISTINCT stay_id) AS relaxed_stays,COUNT(DISTINCT IF(known,stay_id,NULL)) AS strict_stays,
    COUNTIF(completed_ml) AS relaxed_completed_ml_rows,COUNTIF(known AND completed_ml) AS strict_completed_ml_rows,
    COUNTIF(known AND ongoing_ml) AS strict_ongoing_ml_rows_not_counted
  FROM day1
), per_stay AS (
  SELECT stay_id,SUM(IF(completed_ml,amount,0)) AS relaxed_ml,
    SUM(IF(known AND completed_ml,amount,0)) AS strict_ml
  FROM day1 GROUP BY stay_id
), volumes AS (
  SELECT COUNT(*) AS candidates,
    COUNTIF(COALESCE(p.relaxed_ml,0)=0) AS relaxed_zero_ml_stays,
    COUNTIF(COALESCE(p.strict_ml,0)=0) AS strict_zero_ml_stays,
    COUNTIF(p.strict_ml<p.relaxed_ml) AS reduced_volume_stays,
    AVG(COALESCE(p.relaxed_ml,0)) AS mean_relaxed_completed_ml,
    AVG(COALESCE(p.strict_ml,0)) AS mean_strict_completed_ml,
    APPROX_QUANTILES(COALESCE(p.strict_ml,0),100)[OFFSET(50)] AS median_strict_completed_ml,
    APPROX_QUANTILES(COALESCE(p.strict_ml,0),100)[OFFSET(95)] AS p95_strict_completed_ml
  FROM `mimic-iv-data-515903.abi_aki_v31.cohort` c LEFT JOIN per_stay p USING(stay_id)
)
SELECT totals.*,volumes.* FROM totals CROSS JOIN volumes;

-- 4. Medication exposure and CRRT evidence (aggregate, not final labels).
-- Medication: positive administration begun in day 1, no endtime requirement.
-- RRT: separate starttime-based evidence; bound clinical follow-up by death,
-- hospital discharge and ICU discharge/horizon. Earlier RRT is retained for
-- encounter-based early AKI in Python. No final label assignment here.
WITH dictionary AS (
  SELECT itemid,
    CASE
      WHEN REGEXP_CONTAINS(label,r'(?i)^(?:norepinephrine|epinephrine|phenylephrine|vasopressin|dopamine)(?:\b|$)') THEN 'vasopressor'
      WHEN REGEXP_CONTAINS(label,r'(?i)(?:sodium chloride|saline|NaCl).*(?:3%|7\.5%|23\.4%)|(?:3%|7\.5%|23\.4%).*(?:sodium chloride|saline|NaCl)') THEN 'hypertonic_saline'
      WHEN REGEXP_CONTAINS(label,r'(?i)^mannitol(?:\b|$)') THEN 'mannitol'
    END AS concept
  FROM `physionet-data.mimiciv_3_1_icu.d_items`
), mapped AS (
  SELECT itemid,concept FROM dictionary WHERE concept IS NOT NULL
  UNION ALL SELECT itemid,'crrt_input' FROM UNNEST([227536,227525]) AS itemid
), classified AS (
  SELECT m.concept,i.stay_id,i.itemid,
    CAST(i.starttime AS DATETIME)<CAST(c.intime AS DATETIME) AS pre_icu,
    CAST(i.starttime AS DATETIME) BETWEEN CAST(c.intime AS DATETIME) AND CAST(c.prediction_time AS DATETIME) AS day1,
    COALESCE(CAST(i.storetime AS DATETIME)<=CAST(c.prediction_time AS DATETIME),FALSE) AS known,
    CAST(i.starttime AS DATETIME)>CAST(c.prediction_time AS DATETIME)
      AND CAST(i.starttime AS DATETIME)<=LEAST(CAST(c.outtime AS DATETIME),CAST(c.horizon_end AS DATETIME),
      COALESCE(CAST(c.dischtime AS DATETIME),CAST(c.horizon_end AS DATETIME)),
      COALESCE(CAST(c.deathtime AS DATETIME),CAST(c.horizon_end AS DATETIME))) AS outcome_window
  FROM `mimic-iv-data-515903.abi_aki_v31.inputevents` i
  JOIN mapped m USING(itemid)
  JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` c USING(stay_id)
), stats AS (
  SELECT concept,COUNT(*) AS master_rows,COUNT(DISTINCT stay_id) AS master_stays,
    COUNT(DISTINCT itemid) AS observed_ids,
    COUNTIF(pre_icu) AS historical_rows,
    COUNT(DISTINCT IF(pre_icu,stay_id,NULL)) AS historical_stays,
    COUNTIF(day1) AS relaxed_day1_rows,COUNTIF(day1 AND known) AS strict_day1_rows,
    COUNT(DISTINCT IF(day1,stay_id,NULL)) AS relaxed_day1_stays,
    COUNT(DISTINCT IF(day1 AND known,stay_id,NULL)) AS strict_day1_stays,
    COUNT(DISTINCT IF(outcome_window,stay_id,NULL)) AS outcome_window_stays
  FROM classified GROUP BY concept
), mapping_counts AS (
  SELECT concept,COUNT(DISTINCT itemid) AS mapped_ids FROM mapped GROUP BY concept
)
SELECT concept,COALESCE(m.mapped_ids,0) AS mapped_ids,
  COALESCE(s.observed_ids,0) AS observed_ids,COALESCE(s.master_rows,0) AS master_rows,
  COALESCE(s.master_stays,0) AS master_stays,COALESCE(s.historical_rows,0) AS historical_rows,
  COALESCE(s.historical_stays,0) AS historical_stays,
  COALESCE(s.relaxed_day1_rows,0) AS relaxed_day1_rows,COALESCE(s.strict_day1_rows,0) AS strict_day1_rows,
  COALESCE(s.relaxed_day1_stays,0) AS relaxed_day1_stays,COALESCE(s.strict_day1_stays,0) AS strict_day1_stays,
  COALESCE(s.outcome_window_stays,0) AS outcome_window_stays
FROM UNNEST(['mannitol','hypertonic_saline','vasopressor','crrt_input']) AS concept
LEFT JOIN mapping_counts m USING(concept) LEFT JOIN stats s USING(concept)
ORDER BY concept;
