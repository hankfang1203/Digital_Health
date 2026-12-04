
-- =====================================================
-- Query 07: OMR validation
-- MIMIC-IV v3.1
-- =====================================================


-- =====================================================
-- 1. Verify source measurement names
-- =====================================================

SELECT
    o.result_name,
    COUNT(*) AS observations,
    COUNT(DISTINCT c.stay_id) AS stays
FROM `physionet-data.mimiciv_3_1_hosp.omr` o
JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` c
    USING (subject_id)
WHERE LOWER(o.result_name) LIKE '%weight%'
  AND CAST(o.chartdate AS DATETIME)
      BETWEEN DATETIME_SUB(
          CAST(c.intime AS DATETIME),
          INTERVAL 14 DAY
      )
      AND CAST(c.intime AS DATETIME)
GROUP BY o.result_name
ORDER BY observations DESC;


-- =====================================================
-- 2. Master integrity and source parity
-- =====================================================

WITH expected AS (
    SELECT COUNT(*) AS expected_source_rows
    FROM `physionet-data.mimiciv_3_1_hosp.omr` o
    JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` c
        USING (subject_id)
    WHERE o.result_name IN ('Weight (Lbs)', 'Weight')
      AND CAST(o.chartdate AS DATETIME)
          BETWEEN DATETIME_SUB(
              CAST(c.intime AS DATETIME),
              INTERVAL 14 DAY
          )
          AND CAST(c.intime AS DATETIME)
),

actual AS (
    SELECT
        COUNT(*) AS observations,
        COUNT(DISTINCT o.subject_id) AS patients,
        COUNT(DISTINCT c.stay_id) AS stays,

        COUNTIF(c.subject_id IS NULL)
            AS unmatched_subjects,

        COUNTIF(o.chartdate IS NULL)
            AS missing_chartdate,

        COUNTIF(o.result_name IS NULL OR o.result_name NOT IN ('Weight (Lbs)', 'Weight'))
            AS unexpected_result_names,

        COUNTIF(
            CAST(o.chartdate AS DATETIME)
                < DATETIME_SUB(
                    CAST(c.intime AS DATETIME),
                    INTERVAL 14 DAY
                )
            OR CAST(o.chartdate AS DATETIME)
                > CAST(c.intime AS DATETIME)
        ) AS invalid_time_bounds,

        COUNT(*) - COUNT(DISTINCT TO_JSON_STRING(
            STRUCT(
                o.subject_id,
                o.chartdate,
                o.result_name,
                o.result_value, o.seq_num
            )
        )) AS repeated_identical_rows

    FROM `mimic-iv-data-515903.abi_aki_v31.omr` o
    LEFT JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` c
        USING (subject_id)
)

SELECT
    actual.*,
    expected.expected_source_rows,
    observations - expected_source_rows
        AS source_row_count_difference,

    (SELECT COUNT(*)
     FROM `mimic-iv-data-515903.abi_aki_v31.cohort`)
        - stays AS candidates_without_omr_weight

FROM actual
CROSS JOIN expected;


-- =====================================================
-- 3. Weight validity and timestamp diagnostics
-- =====================================================

WITH weights AS (
    SELECT
        c.stay_id,
        o.chartdate,
        CAST(c.intime AS DATETIME) AS intime,
        o.result_value,

        SAFE_CAST(o.result_value AS FLOAT64)
            * 0.45359237 AS kg

    FROM `mimic-iv-data-515903.abi_aki_v31.omr` o
    JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` c
        USING (subject_id)
    WHERE o.result_name = 'Weight (Lbs)'
),

flags AS (
    SELECT *,
        COALESCE(kg > 20 AND kg < 350, FALSE)
            AS valid_weight,

        chartdate = DATE(intime)
            AS same_day

    FROM weights
)

SELECT
    COUNT(*) AS raw_observations,
    COUNT(DISTINCT stay_id) AS raw_stays,

    COUNTIF(result_value IS NULL)
        AS missing_raw_value,

    COUNTIF(result_value IS NOT NULL AND kg IS NULL)
        AS unparseable_value,

    COUNTIF(IS_NAN(kg) OR IS_INF(kg))
        AS nonfinite_value,

    COUNTIF(
        kg IS NOT NULL
        AND NOT IS_NAN(kg)
        AND NOT IS_INF(kg)
        AND (kg <= 20 OR kg >= 350)
    ) AS outside_valid_range,

    COUNTIF(valid_weight)
        AS valid_weight_rows,

    COUNT(DISTINCT IF(valid_weight, stay_id, NULL))
        AS valid_weight_stays,

    COUNTIF(NOT valid_weight)
        AS invalid_weight_rows,

    COUNTIF(same_day)
        AS same_day_rows,

    COUNTIF(same_day AND valid_weight)
        AS valid_same_day_rows,

    COUNT(DISTINCT IF(same_day AND valid_weight, stay_id, NULL))
        AS valid_same_day_stays,

    ROUND(MIN(IF(valid_weight, kg, NULL)), 2)
        AS min_valid_kg,

    ROUND(APPROX_QUANTILES(
        IF(valid_weight, kg, NULL), 100
    )[SAFE_OFFSET(50)], 2)
        AS median_valid_kg,

    ROUND(MAX(IF(valid_weight, kg, NULL)), 2)
        AS max_valid_kg

FROM flags;


-- =====================================================
-- 4. Incremental weight coverage from OMR
-- Compare Query 02 alone against Query 02 + Query 07.
-- =====================================================

WITH bounds AS (
    SELECT
        subject_id,
        stay_id,
        CAST(intime AS DATETIME) AS intime,
        CAST(prediction_time AS DATETIME) AS cutoff,

        DATETIME_SUB(
            CAST(intime AS DATETIME),
            INTERVAL 14 DAY
        ) AS lookback_start,

        LEAST(
            CAST(outtime AS DATETIME),
            CAST(horizon_end AS DATETIME),
            COALESCE(
                CAST(dischtime AS DATETIME),
                CAST(horizon_end AS DATETIME)
            ),
            COALESCE(
                CAST(deathtime AS DATETIME),
                CAST(horizon_end AS DATETIME)
            )
        ) AS followup

    FROM `mimic-iv-data-515903.abi_aki_v31.cohort`
),

-- Normalize Query 02 weight records.
chart_weights AS (
    SELECT
        stay_id,
        CAST(charttime AS DATETIME) AS charttime,
        CAST(storetime AS DATETIME) AS storetime,

        CASE
            WHEN LOWER(TRIM(valueuom)) = 'kg'
                THEN SAFE_CAST(valuenum AS FLOAT64)
            WHEN LOWER(TRIM(valueuom)) IN ('lb', 'lbs')
                THEN SAFE_CAST(valuenum AS FLOAT64)
                    * 0.45359237
        END AS kg

    FROM `mimic-iv-data-515903.abi_aki_v31.chartevents`
    WHERE itemid IN (226512, 224639)
),

-- Normalize Query 07 weight records.
-- Date-only timestamp is treated as midnight.
omr_weights AS (
    SELECT
        b.stay_id,
        CAST(o.chartdate AS DATETIME) AS charttime,
        CAST(o.chartdate AS DATETIME) AS storetime,

        SAFE_CAST(o.result_value AS FLOAT64)
            * 0.45359237 AS kg

    FROM `mimic-iv-data-515903.abi_aki_v31.omr` o
    JOIN bounds b USING (subject_id)
    WHERE o.result_name = 'Weight (Lbs)'
),

-- Combine both sources without discarding provenance.
all_weights AS (
    SELECT *, 'chart' AS source FROM chart_weights
    UNION ALL
    SELECT *, 'omr' AS source FROM omr_weights
),

-- Strict: weight known at prediction time.
-- Retrospective: weight observed within actual follow-up.
modes AS (
    SELECT
        b.*,
        mode,
        IF(mode = 'strict', cutoff, followup)
            AS latest_time
    FROM bounds b
    CROSS JOIN UNNEST(
        ['strict', 'retrospective']
    ) AS mode
),

-- Find the latest pre-ICU weight and earliest ICU weight.
-- Keep the sources separate to assess OMR's contribution.
per_stay AS (
    SELECT
        m.stay_id,
        m.mode,
        m.followup > m.cutoff AS followed_beyond_landmark,

        MAX(IF(
            w.source = 'chart'
            AND w.charttime <= m.intime,
            w.charttime, NULL
        )) AS chart_latest_pre,

        MIN(IF(
            w.source = 'chart'
            AND w.charttime > m.intime,
            w.charttime, NULL
        )) AS chart_first_icu,

        MAX(IF(
            w.source = 'omr',
            w.charttime, NULL
        )) AS omr_latest_pre

    FROM modes m
    LEFT JOIN all_weights w
        ON m.stay_id = w.stay_id

        AND w.kg > 20 AND w.kg < 350

        AND w.charttime
            BETWEEN m.lookback_start AND m.latest_time

        AND (
            w.source != 'omr'
            OR w.charttime <= m.intime
        )

        AND (
            m.mode = 'retrospective'
            OR (
                w.storetime IS NOT NULL
                AND w.storetime <= m.cutoff
            )
        )

    GROUP BY
        m.stay_id,
        m.mode,
        followed_beyond_landmark
),

coverage AS (
    SELECT *,
        (
            chart_latest_pre IS NOT NULL
            OR chart_first_icu IS NOT NULL
        ) AS chart_available,

        omr_latest_pre IS NOT NULL
            AS omr_available

    FROM per_stay
),

-- Report all candidates and the post-landmark subset.
scoped AS (
    SELECT c.*, scope
    FROM coverage c
    CROSS JOIN UNNEST(
        ['all_candidates', 'followed_beyond_landmark']
    ) AS scope
    WHERE scope = 'all_candidates'
       OR followed_beyond_landmark
)

SELECT
    scope,
    mode,
    COUNT(*) AS candidates,

    COUNTIF(chart_available)
        AS chart_only_coverage,

    COUNTIF(omr_available)
        AS omr_coverage,

    COUNTIF(chart_available AND omr_available)
        AS both_sources_available,

    COUNTIF(chart_available OR omr_available)
        AS combined_coverage,

    COUNTIF(NOT chart_available AND omr_available)
        AS stays_recovered_by_omr,

    COUNTIF(NOT chart_available AND NOT omr_available)
        AS stays_without_weight,

    -- OMR takes priority over an ICU chart weight.
    COUNTIF(
        omr_available
        AND chart_latest_pre IS NULL
        AND chart_first_icu IS NOT NULL
    ) AS omr_preferred_over_icu_weight,

    -- OMR has a more recent pre-ICU timestamp.
    COUNTIF(
        omr_latest_pre > chart_latest_pre
    ) AS omr_newer_than_pre_icu_chart,

    -- Equal timestamps: original code does not specify
    -- an explicit source-based tie-breaker.
    COUNTIF(
        omr_latest_pre = chart_latest_pre
    ) AS pre_icu_timestamp_ties,

    ROUND(
        100 * SAFE_DIVIDE(
            COUNTIF(chart_available OR omr_available),
            COUNT(*)
        ), 2
    ) AS combined_coverage_pct

FROM scoped
GROUP BY scope, mode
ORDER BY scope, mode;

-- Original projection drops seq_num and retains only Weight (Lbs).
SELECT result_name, COUNT(*) AS rows_in_export, COUNTIF(seq_num IS NULL) AS missing_sequence
FROM `mimic-iv-data-515903.abi_aki_v31.omr` GROUP BY result_name;
