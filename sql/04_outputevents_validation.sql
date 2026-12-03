-- Query 04: Essential validation | MIMIC-IV v3.1 | GoogleSQL
-- Four independent aggregate SELECTs; no temporary or permanent tables.
-- Section 1 already passed on 2026-12-03. Run sections 2-4 individually.

-- 1. Verify the 12 dictionary mappings (already passed).
SELECT id AS expected_itemid, d.label, d.linksto, d.unitname,
       d.itemid IS NOT NULL AS found,
       IF(id = 227488, 'subtract', 'add') AS net_direction
FROM UNNEST([226557,226558,226559,226560,226561,226563,226564,
             226565,226567,226584,227488,227489]) AS id
LEFT JOIN `physionet-data.mimiciv_3_1_icu.d_items` d ON d.itemid = id
ORDER BY id;

-- 2. Master integrity, source row-count parity and basic value/unit EDA.
-- Integrity anomalies should be zero; invalid raw values are retained intentionally.
WITH expected AS (
    SELECT COUNT(*) AS n
    FROM `physionet-data.mimiciv_3_1_icu.outputevents` o
    JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` c USING (stay_id)
    WHERE o.itemid IN (226557,226558,226559,226560,226561,226563,
                       226564,226565,226567,226584,227488,227489)
      AND CAST(o.charttime AS DATETIME) BETWEEN CAST(c.intime AS DATETIME)
          AND LEAST(CAST(c.outtime AS DATETIME),CAST(c.horizon_end AS DATETIME))
), actual AS (
    SELECT COUNT(*) AS observations, COUNT(DISTINCT o.stay_id) AS stays,
        COUNT(DISTINCT o.subject_id) AS subjects,
        COUNT(DISTINCT o.itemid) AS observed_itemids,
        COUNTIF(c.stay_id IS NULL) AS unmatched_stays,
        COUNTIF(o.subject_id IS DISTINCT FROM c.subject_id OR
                o.hadm_id IS DISTINCT FROM c.hadm_id) AS identifier_mismatches,
        COUNTIF(o.charttime IS NULL OR CAST(o.charttime AS DATETIME) < CAST(c.intime AS DATETIME)
            OR CAST(o.charttime AS DATETIME) > LEAST(CAST(c.outtime AS DATETIME),CAST(c.horizon_end AS DATETIME))) AS invalid_bounds,
        COUNTIF(o.itemid IS NULL OR o.itemid NOT IN (226557,226558,226559,226560,226561,226563,
            226564,226565,226567,226584,227488,227489)) AS unexpected_ids,
        COUNTIF(o.valueuom IS NULL OR LOWER(o.valueuom) != 'ml') AS non_ml_or_missing_unit,
        COUNTIF(SAFE_CAST(o.value AS FLOAT64) IS NULL OR IS_NAN(SAFE_CAST(o.value AS FLOAT64))) AS missing_or_nan_value,
        COUNTIF(IS_INF(SAFE_CAST(o.value AS FLOAT64))) AS infinite_values,
        COUNTIF(SAFE_CAST(o.value AS FLOAT64) < 0) AS negative_raw_values,
        COUNTIF(SAFE_CAST(o.value AS FLOAT64) = 0) AS zero_raw_values,
        COUNTIF(o.itemid = 227488) AS irrigant_input_rows,
        COUNTIF(o.itemid = 227489) AS irrigant_output_rows
    FROM `mimic-iv-data-515903.abi_aki_v31.outputevents` o
    LEFT JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` c USING (stay_id)
)
SELECT actual.*, expected.n AS expected_source_rows,
       observations - expected.n AS source_row_count_difference,
       (SELECT COUNT(*) FROM `mimic-iv-data-515903.abi_aki_v31.cohort`) - stays AS candidates_without_output_rows
FROM actual CROSS JOIN expected;

-- 3. First-day strict vs relaxed: raw rows, timestamps and usable intervals.
-- Aggregate all components before marking any timestamp invalid/late.
-- Compute LAG before rejecting intervals so invalid timestamps remain barriers.
WITH raw AS (
    SELECT o.stay_id, CAST(o.charttime AS DATETIME) AS charttime,
        CAST(o.storetime AS DATETIME) AS storetime, CAST(c.prediction_time AS DATETIME) AS cutoff,
        IF(SAFE_CAST(o.value AS FLOAT64) >= 0 AND LOWER(o.valueuom) = 'ml',
           IF(o.itemid = 227488,-1,1)*SAFE_CAST(o.value AS FLOAT64), NULL) AS signed_ml
    FROM `mimic-iv-data-515903.abi_aki_v31.outputevents` o
    JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` c USING(stay_id)
    WHERE CAST(o.charttime AS DATETIME) BETWEEN CAST(c.intime AS DATETIME) AND CAST(c.prediction_time AS DATETIME)
), points AS (
    SELECT stay_id, charttime, COUNT(*) AS components,
        COUNTIF(storetime IS NULL OR storetime > cutoff) AS unavailable,
        IF(COUNTIF(signed_ml IS NULL)=0,SUM(signed_ml),NULL) AS net_ml
    FROM raw GROUP BY stay_id, charttime
), gaps AS (
    SELECT *, DATETIME_DIFF(charttime,LAG(charttime) OVER(PARTITION BY stay_id ORDER BY charttime),MICROSECOND)/3600000000.0 AS gap_h
    FROM points
), modes AS (
    SELECT *, COALESCE(gap_h > 0 AND gap_h <= 6.000000001 AND net_ml >= 0,FALSE) AS relaxed_valid
    FROM gaps
), stay_summary AS (
    SELECT stay_id, COUNTIF(relaxed_valid) AS relaxed_intervals,
        COUNTIF(relaxed_valid AND unavailable=0) AS strict_intervals,
        SUM(IF(relaxed_valid,gap_h,0)) AS relaxed_hours,
        SUM(IF(relaxed_valid AND unavailable=0,gap_h,0)) AS strict_hours
    FROM modes GROUP BY stay_id
), totals AS (
    SELECT SUM(components) AS relaxed_rows, SUM(components-unavailable) AS strict_available_rows,
        ROUND(100*SAFE_DIVIDE(SUM(unavailable),SUM(components)),3) AS unavailable_row_pct,
        COUNT(*) AS timestamps, COUNTIF(unavailable>0) AS strict_unavailable_timestamps,
        COUNTIF(unavailable>0 AND unavailable<components) AS partially_available_timestamps,
        COUNTIF(net_ml IS NULL OR IS_NAN(net_ml)) AS invalid_net_timestamps,
        COUNTIF(net_ml<0) AS negative_net_timestamps,
        COUNTIF(gap_h>6.000000001) AS over_6h_gaps,
        APPROX_QUANTILES(gap_h,100)[SAFE_OFFSET(50)] AS median_gap_h,
        APPROX_QUANTILES(gap_h,100)[SAFE_OFFSET(95)] AS p95_gap_h,
        COUNTIF(relaxed_valid) AS relaxed_intervals,
        COUNTIF(relaxed_valid AND unavailable=0) AS strict_intervals
    FROM modes
), coverage AS (
    SELECT COUNT(*) AS candidates,
        COUNTIF(COALESCE(s.relaxed_intervals,0)=0) AS relaxed_missing_urine_ml,
        COUNTIF(COALESCE(s.strict_intervals,0)=0) AS strict_missing_urine_ml,
        COUNTIF(s.strict_hours<s.relaxed_hours) AS reduced_coverage_stays,
        AVG(COALESCE(s.relaxed_hours,0)) AS mean_relaxed_covered_h,
        AVG(COALESCE(s.strict_hours,0)) AS mean_strict_covered_h
    FROM `mimic-iv-data-515903.abi_aki_v31.cohort` c LEFT JOIN stay_summary s USING(stay_id)
)
SELECT totals.*, coverage.* FROM totals CROSS JOIN coverage;

-- 4. Preliminary observation adequacy (NOT final labels).
-- Compare strict baseline and retrospective baseline/follow-up coverage.
-- Each required follow-up day needs ONE uninterrupted 6h window, which
-- can consist of many shorter valid intervals. Days with <6h follow-up
-- are not required. Include chart weights and pre-ICU OMR weights.
WITH bounds AS (
    SELECT stay_id, subject_id, CAST(intime AS DATETIME) AS intime,
        CAST(prediction_time AS DATETIME) AS cutoff,
        LEAST(CAST(outtime AS DATETIME),CAST(horizon_end AS DATETIME),
              COALESCE(CAST(dischtime AS DATETIME),CAST(horizon_end AS DATETIME)),
              COALESCE(CAST(deathtime AS DATETIME),CAST(horizon_end AS DATETIME))) AS followup,
        CAST(deathtime AS DATETIME) AS deathtime
    FROM `mimic-iv-data-515903.abi_aki_v31.cohort`
), raw AS (
    SELECT o.stay_id, CAST(o.charttime AS DATETIME) AS charttime,
        CAST(o.storetime AS DATETIME) AS storetime,b.cutoff,b.followup,
        IF(SAFE_CAST(o.value AS FLOAT64)>=0 AND LOWER(o.valueuom)='ml',
           IF(o.itemid=227488,-1,1)*SAFE_CAST(o.value AS FLOAT64),NULL) AS signed_ml
    FROM `mimic-iv-data-515903.abi_aki_v31.outputevents` o JOIN bounds b USING(stay_id)
), points AS (
    SELECT stay_id,charttime,ANY_VALUE(cutoff) AS cutoff,ANY_VALUE(followup) AS followup,
        COUNTIF(storetime IS NULL OR storetime>cutoff) AS unavailable,
        IF(COUNTIF(signed_ml IS NULL)=0,SUM(signed_ml),NULL) AS net_ml
    FROM raw GROUP BY stay_id,charttime
), modes AS (
    SELECT p.*, mode FROM points p CROSS JOIN UNNEST(['strict','retro']) AS mode
    WHERE (mode='strict' AND charttime<=cutoff) OR (mode='retro' AND charttime<=followup)
), gaps AS (
    SELECT *, LAG(charttime) OVER(PARTITION BY stay_id,mode ORDER BY charttime) AS left_time
    FROM modes
), usable AS (
    SELECT stay_id,mode,left_time,charttime
    FROM gaps WHERE DATETIME_DIFF(charttime,left_time,MICROSECOND) BETWEEN 1 AND 21600000000
        AND net_ml>=0 AND (mode!='strict' OR unavailable=0)
), breaks AS (
    SELECT *, LAG(charttime) OVER(PARTITION BY stay_id,mode ORDER BY charttime) AS previous_right
    FROM usable
), islands AS (
    SELECT *,SUM(IF(previous_right=left_time,0,1)) OVER(PARTITION BY stay_id,mode ORDER BY charttime ROWS UNBOUNDED PRECEDING) AS run_id
    FROM breaks
), runs AS (
    SELECT stay_id,mode,MIN(left_time) AS run_start,MAX(charttime) AS run_end
    FROM islands GROUP BY stay_id,mode,run_id
), baseline AS (
    SELECT b.stay_id,
        COUNTIF(r.mode='strict' AND DATETIME_DIFF(r.run_end,r.run_start,MICROSECOND)>=21600000000)>0 AS strict_window,
        COUNTIF(r.mode='retro' AND DATETIME_DIFF(LEAST(r.run_end,b.cutoff),r.run_start,MICROSECOND)>=21600000000)>0 AS retro_window
    FROM bounds b LEFT JOIN runs r USING(stay_id) GROUP BY b.stay_id
), days AS (
    SELECT b.stay_id, day, DATETIME_ADD(b.intime,INTERVAL ((day-1)*24) HOUR) AS day_start,
        LEAST(b.followup,DATETIME_ADD(b.intime,INTERVAL (day*24) HOUR)) AS day_end
    FROM bounds b CROSS JOIN UNNEST(GENERATE_ARRAY(2,7)) AS day
), daily AS (
    SELECT d.stay_id,d.day,
        COUNTIF(DATETIME_DIFF(LEAST(r.run_end,d.day_end),GREATEST(r.run_start,d.day_start),MICROSECOND)>=21600000000)>0 AS covered
    FROM days d LEFT JOIN runs r ON d.stay_id=r.stay_id AND r.mode='retro'
    WHERE DATETIME_DIFF(d.day_end,d.day_start,MICROSECOND)>=21600000000
    GROUP BY d.stay_id,d.day
), day_summary AS (
    SELECT stay_id,COUNT(*) AS required_days,COUNTIF(NOT covered) AS missing_days FROM daily GROUP BY stay_id
), weight_candidates AS (
    SELECT ce.stay_id,CAST(ce.charttime AS DATETIME) AS charttime,CAST(ce.storetime AS DATETIME) AS storetime,
        CASE WHEN LOWER(TRIM(ce.valueuom))='kg' THEN SAFE_CAST(ce.valuenum AS FLOAT64)
             WHEN LOWER(TRIM(ce.valueuom)) IN ('lb','lbs') THEN SAFE_CAST(ce.valuenum AS FLOAT64)*0.45359237 END AS kg
    FROM `mimic-iv-data-515903.abi_aki_v31.chartevents` ce WHERE itemid IN (226512,224639)
    UNION ALL
    SELECT b.stay_id,CAST(o.chartdate AS DATETIME),CAST(o.chartdate AS DATETIME),SAFE_CAST(o.result_value AS FLOAT64)*0.45359237
    FROM `physionet-data.mimiciv_3_1_hosp.omr` o JOIN bounds b USING(subject_id)
    WHERE o.result_name='Weight (Lbs)' AND CAST(o.chartdate AS DATETIME) BETWEEN DATETIME_SUB(b.intime,INTERVAL 14 DAY) AND b.intime
), weights AS (
    SELECT b.stay_id,
        COUNTIF(w.charttime<=b.cutoff AND w.storetime<=b.cutoff)>0 AS strict_weight,
        COUNTIF(w.charttime<=b.followup)>0 AS retro_weight
    FROM bounds b LEFT JOIN weight_candidates w ON b.stay_id=w.stay_id
       AND w.charttime>=DATETIME_SUB(b.intime,INTERVAL 14 DAY) AND w.kg>20 AND w.kg<350
    GROUP BY b.stay_id
), diagnostic AS (
    SELECT b.stay_id,bl.strict_window,bl.retro_window,w.strict_weight,w.retro_weight,
        COALESCE(d.required_days,0) AS required_days,COALESCE(d.missing_days,0) AS missing_days
    FROM bounds b JOIN baseline bl USING(stay_id) JOIN weights w USING(stay_id)
    LEFT JOIN day_summary d USING(stay_id)
    -- Restrict diagnostics to stays followed beyond the landmark and not dying during follow-up.
    -- Does not exclude early AKI, evolving AKI, or positive outcomes; not a negative cohort.
    WHERE b.followup>b.cutoff AND (b.deathtime IS NULL OR b.deathtime>b.followup)
)
SELECT COUNT(*) AS alive_post_landmark_candidates,
    COUNTIF(strict_weight) AS strict_weight_available,
    COUNTIF(retro_weight) AS retro_weight_available,
    COUNTIF(strict_window AND strict_weight) AS strict_baseline_assessable,
    COUNTIF(retro_window AND retro_weight) AS retro_baseline_assessable,
    COUNTIF(required_days=0) AS no_required_followup_days,
    COUNTIF(required_days>0 AND missing_days=0) AS all_required_days_covered,
    COUNTIF(required_days>0 AND missing_days>0) AS fail_daily_coverage_only,
    COUNTIF(required_days>0 AND (missing_days>0 OR NOT retro_weight)) AS fail_daily_coverage_or_weight,
    COUNTIF(required_days=0 OR (missing_days=0 AND retro_weight)) AS pass_daily_urine_rule,
    COUNTIF(required_days>0 AND (missing_days>0 OR NOT retro_weight)) AS fail_daily_urine_rule
FROM diagnostic;
