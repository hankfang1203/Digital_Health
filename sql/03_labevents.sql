-- ==================================================
-- Query 03: Extract laboratory events
-- Dataset: MIMIC-IV v3.1
-- ==================================================

CREATE TABLE
    `mimic-iv-data-515903.abi_aki_v31.labevents`
AS

WITH

-- ==================================================
-- A. Define cohort-specific time boundaries
-- ==================================================
-- Retain laboratory measurements from seven days
-- before ICU admission, or before encounter start for creatinine only.
--
-- End extraction at ICU discharge or ICU hour 168,
-- whichever occurs first.

cohort_bounds AS (
    SELECT
        subject_id,
        hadm_id,
        stay_id,

        DATETIME_SUB(
            CAST(intime AS DATETIME),
            INTERVAL 7 DAY
        ) AS extraction_start,
        DATETIME_SUB(LEAST(CAST(intime AS DATETIME), COALESCE(CAST(admittime AS DATETIME), CAST(intime AS DATETIME)), COALESCE(CAST(edregtime AS DATETIME), CAST(intime AS DATETIME))), INTERVAL 7 DAY) AS creat_start,

        LEAST(
            CAST(outtime AS DATETIME),
            CAST(horizon_end AS DATETIME)
        ) AS extraction_end

    FROM `mimic-iv-data-515903.abi_aki_v31.cohort`
),

-- ==================================================
-- B. Identify relevant laboratory item IDs
-- ==================================================
-- Preserve the original implementation's 12 fixed
-- laboratory IDs.
--
-- Dynamically identify blood myoglobin and urine
-- protein using exact dictionary matches.

lab_items AS (
    SELECT DISTINCT itemid

    FROM `physionet-data.mimiciv_3_1_hosp.d_labitems`

    WHERE itemid IN (

        -- Kidney function
        50912,  -- Creatinine
        51006,  -- Blood urea nitrogen

        -- Electrolytes and acid-base balance
        50983,  -- Sodium
        50971,  -- Potassium
        50882,  -- Bicarbonate

        -- Metabolic measurements
        50931,  -- Glucose
        50813,  -- Lactate

        -- Blood composition
        51222,  -- Hemoglobin
        51265,  -- Platelets
        51301,  -- White blood cells

        -- Other laboratory measurements
        50885,  -- Bilirubin
        50910   -- Creatine kinase
    )

    OR (label = 'Myoglobin' AND fluid = 'Blood')
    OR (label = 'Protein' AND fluid = 'Urine')
),

-- ==================================================
-- C. Retrieve and associate laboratory observations
-- ==================================================
-- Join on subject_id rather than hadm_id.
--
-- This preserves historical laboratory records from
-- previous admissions and records with missing hadm_id.
--
-- Assign the index admission and ICU stay identifiers
-- while retaining the original laboratory admission ID
-- separately as source_hadm_id.

selected_lab_events AS (
    SELECT
        le.labevent_id,

        c.subject_id,
        c.hadm_id,
        c.stay_id,

        le.hadm_id AS source_hadm_id,

        le.itemid,
        le.charttime,
        le.storetime,
        le.value,
        le.valuenum,
        le.valueuom,

        IF(le.itemid = 50912, c.creat_start, c.extraction_start) AS extraction_start,
        c.extraction_end

    FROM `physionet-data.mimiciv_3_1_hosp.labevents` AS le

    INNER JOIN cohort_bounds AS c
        ON le.subject_id = c.subject_id

    INNER JOIN lab_items AS li
        ON le.itemid = li.itemid
),

-- ==================================================
-- D. Apply temporal restrictions
-- ==================================================
-- Retain historical, first-day and follow-up labs.
--
-- Do not filter by storetime, measurement units,
-- numerical validity or physiological ranges here.
--
-- These checks are performed separately during
-- feature engineering and AKI ascertainment.

filtered_lab_events AS (
    SELECT
        labevent_id,
        subject_id,
        hadm_id,
        stay_id,
        source_hadm_id,
        itemid,
        charttime,
        storetime,
        value,
        valuenum,
        valueuom

    FROM selected_lab_events

    WHERE CAST(charttime AS DATETIME)
        BETWEEN extraction_start
            AND extraction_end
)

-- ==================================================
-- Output
-- ==================================================
-- Preserve individual raw laboratory observations
-- without aggregation, normalization or imputation.

SELECT *
FROM filtered_lab_events;
