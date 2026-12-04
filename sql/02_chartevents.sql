-- ==================================================
-- Query 02: Extract ICU chart events
-- Dataset: MIMIC-IV v3.1
-- ==================================================

CREATE TABLE `mimic-iv-data-515903.abi_aki_v31.chartevents` AS

WITH

-- ==================================================
-- A. Define cohort-specific time boundaries
-- ==================================================
-- Allow a 14-day body-size lookback.
-- End extraction at ICU discharge or hour 168,
-- whichever occurs first.

cohort_bounds AS (
    SELECT
        subject_id,
        hadm_id,
        stay_id,

        CAST(intime AS DATETIME) AS intime,

        DATETIME_SUB(
            CAST(intime AS DATETIME),
            INTERVAL 14 DAY
        ) AS body_size_start,

        LEAST(
            CAST(outtime AS DATETIME),
            CAST(horizon_end AS DATETIME)
        ) AS extraction_end

    FROM `mimic-iv-data-515903.abi_aki_v31.cohort`
),

-- ==================================================
-- B. Select relevant chart observations
-- ==================================================
-- Join by stay_id and retain the original 39 plus five custom IDs, values, units and timestamps.

selected_chart_events AS (
    SELECT
        ce.subject_id,
        ce.hadm_id,
        ce.stay_id,
        ce.itemid,
        ce.charttime,
        ce.storetime,
        ce.value,
        ce.valuenum,
        ce.valueuom,

        c.intime,
        c.body_size_start,
        c.extraction_end

    FROM `physionet-data.mimiciv_3_1_icu.chartevents` AS ce

    INNER JOIN cohort_bounds AS c
        ON ce.stay_id = c.stay_id

    WHERE ce.itemid IN (

        -- Heart rate
        220045,

        -- Systolic blood pressure
        220050, 220179, 225309,

        -- Diastolic blood pressure
        220051, 220180, 225310,

        -- Mean arterial pressure
        220052, 220181, 225312,

        -- Respiratory rate
        220210, 224690,

        -- Oxygen saturation
        220277,

        -- Temperature
        223761, 223762,

        -- Weight
        226512, 224639, 226531,

        -- Height
        226707, 226730,

        -- Glasgow Coma Scale components
        220739, 223900, 223901,

        -- Intracranial pressure
        220765,

        -- Numeric RRT indicators
        226499, 224154, 225183, 227438,
        224191, 225806, 225807,
        228004, 228005, 228006,
        224144, 224145, 224153, 226457,

        -- Textual RRT indicators
        227290, 225965,
        226732, 223849, 229314, 223848
    )
),

-- ==================================================
-- C. Apply temporal restrictions
-- ==================================================
-- Retain ordinary observations from ICU admission.
-- Allow historical body-size measurements.
-- Preserve storetime without filtering on it.

filtered_chart_events AS (
    SELECT
        subject_id,
        hadm_id,
        stay_id,
        itemid,
        charttime,
        storetime,
        value,
        valuenum,
        valueuom

    FROM selected_chart_events

    WHERE CAST(charttime AS DATETIME)
        <= extraction_end

    AND (
        CAST(charttime AS DATETIME) >= intime

        OR (
            itemid IN (
                226512, 224639, 226531,
                226707, 226730
            )

            AND CAST(charttime AS DATETIME)
                >= body_size_start
        )
    )
)

-- ==================================================
-- Output
-- ==================================================
-- Save individual raw observations without
-- aggregation, normalization or imputation.

SELECT *
FROM filtered_chart_events;
