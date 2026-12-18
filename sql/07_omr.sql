
-- Query 07: Extract historical OMR weight records
-- MIMIC-IV v3.1

CREATE TABLE `mimic-iv-data-515903.abi_aki_v31.omr` AS

-- A. Define the historical weight window.
WITH cohort_bounds AS (
    SELECT
        subject_id,
        CAST(intime AS DATETIME) AS intime,
        DATETIME_SUB(
            CAST(intime AS DATETIME),
            INTERVAL 14 DAY
        ) AS lookback_start
    FROM `mimic-iv-data-515903.abi_aki_v31.cohort`
)

-- B. Retrieve raw OMR weight measurements.
SELECT
    o.subject_id,
    o.chartdate,
    o.result_name,
    o.result_value,
    o.seq_num
FROM `physionet-data.mimiciv_3_1_hosp.omr` o
INNER JOIN cohort_bounds c USING (subject_id)

-- C. Restrict the measurement type and time window.
WHERE o.result_name IN ('Weight (Lbs)', 'Weight')
  AND CAST(o.chartdate AS DATETIME)
      BETWEEN c.lookback_start AND c.intime;
