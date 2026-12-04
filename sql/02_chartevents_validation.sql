
-- ==================================================
-- Query 02: Chart events validation
-- Dataset: MIMIC-IV v3.1
-- ==================================================
--
-- Prerequisites:
--   01_cohort.sql
--   02_chartevents.sql
-- Historical reference counts below describe the original 39 items.
--
-- All statements are read-only and can be executed
-- individually or sequentially.
-- ==================================================


-- ==================================================
-- A. PREREQUISITE VALIDATION
-- ==================================================


-- --------------------------------------------------
-- A1. Verify dictionary uniqueness
-- --------------------------------------------------
-- Expected: total_rows = unique_itemids
--           missing_itemids = 0

SELECT
    'd_items' AS dictionary,
    COUNT(*) AS total_rows,
    COUNT(DISTINCT itemid) AS unique_itemids,
    COUNTIF(itemid IS NULL) AS missing_itemids

FROM `physionet-data.mimiciv_3_1_icu.d_items`

UNION ALL

SELECT
    'd_labitems',
    COUNT(*),
    COUNT(DISTINCT itemid),
    COUNTIF(itemid IS NULL)

FROM `physionet-data.mimiciv_3_1_hosp.d_labitems`;


-- --------------------------------------------------
-- A2. Verify the candidate cohort
-- --------------------------------------------------
-- Expected: 9,983 rows, patients and stays
--           0 invalid ICU intervals
--           0 missing identifiers

SELECT
    COUNT(*) AS total_rows,
    COUNT(DISTINCT subject_id) AS unique_patients,
    COUNT(DISTINCT stay_id) AS unique_stays,

    COUNTIF(
        intime IS NULL
        OR outtime IS NULL
        OR outtime <= intime
    ) AS invalid_icu_intervals,

    COUNTIF(
        subject_id IS NULL
        OR hadm_id IS NULL
        OR stay_id IS NULL
    ) AS missing_identifiers

FROM `mimic-iv-data-515903.abi_aki_v31.cohort`;


-- --------------------------------------------------
-- A3. Verify all 44 selected chart item IDs
-- --------------------------------------------------
-- Expected: 44 FOUND
--           0 MISSING
--           0 WRONG TABLE

WITH expected_items AS (
    SELECT itemid
    FROM UNNEST([
        -- Vital signs
        220045,
        220050, 220179, 225309,
        220051, 220180, 225310,
        220052, 220181, 225312,
        220210, 224690,
        220277,
        223761, 223762,

        -- Weight and height
        226512, 224639,
        226707, 226730,

        -- Neurological measurements
        220739, 223900, 223901,
        220765,

        -- Numeric RRT indicators
        226499, 224154, 225183, 227438,
        224191, 225806, 225807,
        228004, 228005, 228006,
        224144, 224145, 224153, 226457,

        -- Textual RRT indicators
        227290, 225965, 226732, 223849, 229314, 223848, 226531
    ]) AS itemid
)

SELECT
    e.itemid,
    d.label,
    d.abbreviation,
    d.category,
    d.linksto,
    d.unitname,
    d.param_type,

    CASE
        WHEN d.itemid IS NULL THEN 'MISSING'
        WHEN d.linksto IS NULL
            OR d.linksto != 'chartevents'
            THEN 'WRONG TABLE'
        ELSE 'FOUND'
    END AS verification

FROM expected_items AS e

LEFT JOIN `physionet-data.mimiciv_3_1_icu.d_items` AS d
    USING (itemid)

ORDER BY e.itemid;


-- ==================================================
-- B. MASTER TABLE VALIDATION
-- ==================================================


-- --------------------------------------------------
-- B1. Overall extraction statistics
-- --------------------------------------------------
-- Reference results:
--   Total observations: 6,824,621
--   Unique observed item IDs: 36
--   Missing valuenum: 4,145 (categorical CRRT mode)
--
-- Expected:
--   Unique stays/patients <= 9,983
--   Missing charttime = 0

SELECT
    COUNT(*) AS total_observations,

    COUNT(DISTINCT subject_id) AS unique_patients,
    COUNT(DISTINCT stay_id) AS unique_stays,
    COUNT(DISTINCT itemid) AS unique_itemids,

    COUNTIF(charttime IS NULL) AS missing_charttime,
    COUNTIF(storetime IS NULL) AS missing_storetime,

    COUNTIF(valuenum IS NULL) AS missing_valuenum,
    COUNTIF(value IS NULL) AS missing_value,

    COUNTIF(
        subject_id IS NULL
        OR hadm_id IS NULL
        OR stay_id IS NULL
    ) AS missing_identifiers

FROM `mimic-iv-data-515903.abi_aki_v31.chartevents`;


-- --------------------------------------------------
-- B2. Verify temporal restrictions and linkage
-- --------------------------------------------------
-- Expected: all six counts equal zero.

SELECT
    COUNTIF(c.stay_id IS NULL)
        AS unmatched_stays,

    COUNTIF(
        ce.subject_id IS DISTINCT FROM c.subject_id
        OR ce.hadm_id IS DISTINCT FROM c.hadm_id
    ) AS identifier_mismatches,

    COUNTIF(
        CAST(ce.charttime AS DATETIME)
        > LEAST(
            CAST(c.outtime AS DATETIME),
            CAST(c.horizon_end AS DATETIME)
        )
    ) AS beyond_extraction_end,

    COUNTIF(
        CAST(ce.charttime AS DATETIME)
            < CAST(c.intime AS DATETIME)

        AND ce.itemid NOT IN (
            226512, 224639, 226707, 226730, 226531
        )
    ) AS invalid_pre_icu_events,

    COUNTIF(
        CAST(ce.charttime AS DATETIME)
        < DATETIME_SUB(
            CAST(c.intime AS DATETIME),
            INTERVAL 14 DAY
        )
    ) AS beyond_lookback,

    COUNTIF(
        ce.itemid IS NULL OR ce.itemid NOT IN (
            220045, 220050, 220179, 225309,
            220051, 220180, 225310,
            220052, 220181, 225312,
            220210, 224690, 220277,
            223761, 223762,
            226512, 224639, 226707, 226730,
            220739, 223900, 223901, 220765,
            226499, 224154, 225183, 227438,
            224191, 225806, 225807,
            228004, 228005, 228006,
            224144, 224145, 224153, 226457,
            227290, 225965, 226732, 223849, 229314, 223848, 226531
        )
    ) AS unexpected_itemids

FROM `mimic-iv-data-515903.abi_aki_v31.chartevents` AS ce

LEFT JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` AS c
    ON ce.stay_id = c.stay_id;


-- --------------------------------------------------
-- B3. Distribution across time windows
-- --------------------------------------------------
-- Reference results:
--   Pre-ICU:        18,229 (0.27%)
--   First 24h:   2,064,678 (30.25%)
--   After 24h:   4,741,714 (69.48%)
--
-- Unique stay counts may overlap across windows.

WITH event_windows AS (
    SELECT
        ce.stay_id,

        CASE
            WHEN CAST(ce.charttime AS DATETIME)
                < CAST(c.intime AS DATETIME)
                THEN '1. Pre-ICU'

            WHEN CAST(ce.charttime AS DATETIME)
                <= CAST(c.prediction_time AS DATETIME)
                THEN '2. First 24 hours'

            ELSE '3. After 24 hours'
        END AS time_window

    FROM `mimic-iv-data-515903.abi_aki_v31.chartevents` AS ce

    INNER JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` AS c
        ON ce.stay_id = c.stay_id
)

SELECT
    time_window,
    COUNT(*) AS observations,
    COUNT(DISTINCT stay_id) AS unique_stays,

    ROUND(
        100.0 * COUNT(*) / SUM(COUNT(*)) OVER (),
        2
    ) AS percentage

FROM event_windows

GROUP BY time_window
ORDER BY time_window;


-- ==================================================
-- C. STRICT VS. RELAXED COMPARISON
-- ==================================================


-- --------------------------------------------------
-- C1. Compare overall table sizes
-- --------------------------------------------------
-- Reference results:
--   Master:  6,824,621
--   Relaxed: 2,064,678
--   Strict:  2,013,832
--
-- Expected: strict <= relaxed <= master

SELECT
    'Master' AS version,
    COUNT(*) AS observations,
    COUNT(DISTINCT stay_id) AS unique_stays,
    COUNT(DISTINCT itemid) AS unique_itemids

FROM `mimic-iv-data-515903.abi_aki_v31.chartevents`

UNION ALL

SELECT
    'Relaxed',
    COUNT(*),
    COUNT(DISTINCT stay_id),
    COUNT(DISTINCT itemid)

FROM (SELECT x.* FROM `mimic-iv-data-515903.abi_aki_v31.chartevents` x JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` b USING (stay_id) WHERE x.charttime BETWEEN b.intime AND b.prediction_time)

UNION ALL

SELECT
    'Strict',
    COUNT(*),
    COUNT(DISTINCT stay_id),
    COUNT(DISTINCT itemid)

FROM (SELECT x.* FROM `mimic-iv-data-515903.abi_aki_v31.chartevents` x JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` b USING (stay_id) WHERE x.charttime BETWEEN b.intime AND b.prediction_time AND x.storetime <= b.prediction_time);


-- --------------------------------------------------
-- C2. Overall storetime attrition
-- --------------------------------------------------
-- Reference results:
--   Relaxed observations: 2,064,678
--   Missing storetime:            0
--   Late storetime:          50,846
--   Strict observations:  2,013,832
--   Observation loss:         2.46%
--
-- Expected:
-- relaxed = strict + missing + late

SELECT
    COUNT(*) AS relaxed_observations,

    COUNTIF(
        ce.storetime IS NULL
    ) AS missing_storetime,

    COUNTIF(
        CAST(ce.storetime AS DATETIME)
        > CAST(c.prediction_time AS DATETIME)
    ) AS late_storetime,

    COUNTIF(
        CAST(ce.storetime AS DATETIME)
        <= CAST(c.prediction_time AS DATETIME)
    ) AS strict_observations,

    ROUND(
        100.0 * SAFE_DIVIDE(
            COUNTIF(
                ce.storetime IS NULL

                OR CAST(ce.storetime AS DATETIME)
                    > CAST(c.prediction_time AS DATETIME)
            ),
            COUNT(*)
        ),
        2
    ) AS loss_pct

FROM (SELECT x.* FROM `mimic-iv-data-515903.abi_aki_v31.chartevents` x JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` b USING (stay_id) WHERE x.charttime BETWEEN b.intime AND b.prediction_time) AS ce

INNER JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` AS c
    ON ce.stay_id = c.stay_id;


-- --------------------------------------------------
-- C3. Verify strict table time restrictions
-- --------------------------------------------------
-- Expected: all three counts equal zero.

SELECT
    COUNTIF(
        CAST(ce.charttime AS DATETIME)
            < CAST(c.intime AS DATETIME)

        OR CAST(ce.charttime AS DATETIME)
            > CAST(c.prediction_time AS DATETIME)
    ) AS invalid_charttime,

    COUNTIF(
        ce.storetime IS NULL
    ) AS missing_storetime,

    COUNTIF(
        CAST(ce.storetime AS DATETIME)
        > CAST(c.prediction_time AS DATETIME)
    ) AS late_storetime

FROM (SELECT x.* FROM `mimic-iv-data-515903.abi_aki_v31.chartevents` x JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` b USING (stay_id) WHERE x.charttime BETWEEN b.intime AND b.prediction_time AND x.storetime <= b.prediction_time) AS ce

INNER JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` AS c
    ON ce.stay_id = c.stay_id;


-- --------------------------------------------------
-- C4. Compare attrition by item ID
-- --------------------------------------------------
-- Distinguish observation loss from patient coverage
-- loss. Losing individual measurements does not
-- necessarily make the corresponding feature missing.
--
-- Core vital signs and GCS exhibit minimal patient
-- coverage loss under the strict policy.

WITH item_statistics AS (
    SELECT
        ce.itemid,

        COUNT(*) AS relaxed_observations,

        COUNTIF(
            ce.storetime IS NULL
        ) AS missing_storetime,

        COUNTIF(
            CAST(ce.storetime AS DATETIME)
                > CAST(c.prediction_time AS DATETIME)
        ) AS late_storetime,

        COUNTIF(
            CAST(ce.storetime AS DATETIME)
                <= CAST(c.prediction_time AS DATETIME)
        ) AS strict_observations,

        COUNT(DISTINCT ce.stay_id)
            AS relaxed_patients,

        COUNT(DISTINCT CASE
            WHEN CAST(ce.storetime AS DATETIME)
                <= CAST(c.prediction_time AS DATETIME)
            THEN ce.stay_id
        END) AS strict_patients

    FROM (SELECT x.* FROM `mimic-iv-data-515903.abi_aki_v31.chartevents` x JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` b USING (stay_id) WHERE x.charttime BETWEEN b.intime AND b.prediction_time) AS ce

    INNER JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` AS c
        ON ce.stay_id = c.stay_id

    GROUP BY ce.itemid
)

SELECT
    s.itemid,
    d.label,

    s.relaxed_observations,
    s.strict_observations,
    s.missing_storetime,
    s.late_storetime,

    ROUND(
        100.0 * (
            1 - SAFE_DIVIDE(
                s.strict_observations,
                s.relaxed_observations
            )
        ),
        2
    ) AS observation_loss_pct,

    s.relaxed_patients,
    s.strict_patients,

    ROUND(
        100.0 * (
            1 - SAFE_DIVIDE(
                s.strict_patients,
                s.relaxed_patients
            )
        ),
        2
    ) AS patient_coverage_loss_pct

FROM item_statistics AS s

LEFT JOIN `physionet-data.mimiciv_3_1_icu.d_items` AS d
    USING (itemid)

ORDER BY observation_loss_pct DESC;


-- ==================================================
-- D. CLINICAL DATA VALIDATION AND EDA
-- ==================================================


-- --------------------------------------------------
-- D1. Measurement unit distribution
-- --------------------------------------------------
-- Verify compatibility with Python normalization.
--
-- Expected conversions:
--   Temperature: Fahrenheit -> Celsius
--   Weight: lb/lbs -> kg, if applicable
--   Height: inch -> cm
--
-- GCS scores and CRRT mode may have NULL units.
-- CRRT mode is categorical and has NULL valuenum.

SELECT
    ce.itemid,
    d.label,
    ce.valueuom,

    COUNT(*) AS observations,

    COUNTIF(
        ce.valuenum IS NOT NULL
    ) AS numeric_observations

FROM `mimic-iv-data-515903.abi_aki_v31.chartevents` AS ce

LEFT JOIN `physionet-data.mimiciv_3_1_icu.d_items` AS d
    USING (itemid)

GROUP BY
    ce.itemid,
    d.label,
    ce.valueuom

ORDER BY
    ce.itemid,
    observations DESC;


-- --------------------------------------------------
-- D2. Master item-level measurement coverage
-- --------------------------------------------------
-- Calculate the percentage of candidate patients
-- with at least one record of each observed item.
--
-- Includes historical, first-day and later records.
-- This is not final preprocessed feature coverage.
--
-- Items with no observations will not appear.
-- Multiple item IDs for the same clinical concept
-- must be combined using a union of patients.

WITH item_statistics AS (
    SELECT
        itemid,
        COUNT(*) AS observations,

        COUNT(DISTINCT stay_id)
            AS patients_with_records,

        COUNTIF(valuenum IS NULL)
            AS missing_valuenum

    FROM `mimic-iv-data-515903.abi_aki_v31.chartevents`

    GROUP BY itemid
),

cohort_size AS (
    SELECT COUNT(*) AS n
    FROM `mimic-iv-data-515903.abi_aki_v31.cohort`
)

SELECT
    s.itemid,
    d.label,
    s.observations,
    s.patients_with_records,

    ROUND(
        100.0 * s.patients_with_records / c.n,
        2
    ) AS coverage_pct,

    s.missing_valuenum

FROM item_statistics AS s

LEFT JOIN `physionet-data.mimiciv_3_1_icu.d_items` AS d
    USING (itemid)

CROSS JOIN cohort_size AS c

ORDER BY coverage_pct DESC;


-- --------------------------------------------------
-- D3. Active RRT evidence
-- --------------------------------------------------
-- Reproduce the original implementation's criteria:
--   Numeric RRT indicators: valuenum > 0
--   CRRT mode: CVVH, CVVHD, CVVHDF or SCUF
--   PD catheter status: In use
--
-- Reference results:
--   Active RRT observations: 55,113
--   Patients with chart RRT:    120
--   Early chart RRT:             29
--   Later chart RRT:            118
--
-- Early and later groups may overlap.
-- These are NOT final AKI labels.

WITH active_rrt AS (
    SELECT
        stay_id,
        charttime,
        storetime,
        itemid

    FROM `mimic-iv-data-515903.abi_aki_v31.chartevents`

    WHERE (
        itemid IN (
            226499, 224154, 225183, 227438,
            224191, 225806, 225807,
            228004, 228005, 228006,
            224144, 224145, 224153, 226457
        )

        AND valuenum > 0
    )

    OR (
        itemid = 227290

        AND value IN (
            'CVVH', 'CVVHD', 'CVVHDF', 'SCUF'
        )
    )

    OR (
        itemid = 225965

        AND value = 'In use'
    )
)

SELECT
    COUNT(*) AS active_rrt_observations,

    COUNT(DISTINCT r.stay_id)
        AS patients_with_chart_rrt,

    COUNT(DISTINCT CASE
        WHEN CAST(r.charttime AS DATETIME)
            <= CAST(c.prediction_time AS DATETIME)
        THEN r.stay_id
    END) AS patients_with_early_chart_rrt,

    COUNT(DISTINCT CASE
        WHEN CAST(r.charttime AS DATETIME)
            > CAST(c.prediction_time AS DATETIME)
        THEN r.stay_id
    END) AS patients_with_later_chart_rrt

FROM active_rrt AS r

INNER JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` AS c
    ON r.stay_id = c.stay_id;


-- --------------------------------------------------
-- D4. Historical body-size coverage
-- --------------------------------------------------
-- Additional follow-up diagnostic.
--
-- Unlike the first-day auxiliary tables, this check
-- includes the 14-day pre-ICU body-size lookback.
--
-- Admission weight has 9,807 covered patients in
-- the master table, but only 183 relaxed and 165
-- strict first-day patients.
--
-- Investigate whether historical weight records
-- recover this coverage under both policies.
--
-- OMR weight is not included in this diagnostic.

WITH body_size AS (
    SELECT
        ce.itemid,
        ce.stay_id,

        CAST(ce.charttime AS DATETIME) AS charttime,
        CAST(ce.storetime AS DATETIME) AS storetime,

        CAST(c.intime AS DATETIME) AS intime,
        CAST(c.prediction_time AS DATETIME)
            AS prediction_time

    FROM `mimic-iv-data-515903.abi_aki_v31.chartevents` AS ce

    INNER JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` AS c
        USING (stay_id)

    WHERE ce.itemid IN (
        226512, 224639, 226707, 226730
    )
)

SELECT
    b.itemid,
    d.label,

    COUNT(DISTINCT b.stay_id)
        AS all_patients,

    COUNT(DISTINCT IF(
        charttime < intime,
        b.stay_id,
        NULL
    )) AS pre_icu_patients,

    COUNT(DISTINCT IF(
        charttime <= prediction_time,
        b.stay_id,
        NULL
    )) AS relaxed_patients,

    COUNT(DISTINCT IF(
        charttime <= prediction_time
        AND storetime IS NOT NULL
        AND storetime <= prediction_time,
        b.stay_id,
        NULL
    )) AS strict_patients

FROM body_size AS b

LEFT JOIN `physionet-data.mimiciv_3_1_icu.d_items` AS d
    USING (itemid)

GROUP BY b.itemid, d.label

ORDER BY b.itemid;

-- Restore the original subset by excluding the five additions.
SELECT COUNT(*) AS expanded_rows,
 COUNTIF(itemid NOT IN (226732,223849,229314,223848,226531)) AS original_rows
FROM `mimic-iv-data-515903.abi_aki_v31.chartevents`;
