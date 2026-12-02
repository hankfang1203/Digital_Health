-- ==================================================
-- Query 02: Chart events variants
-- ==================================================


-- ==================================================
-- A. Relaxed table (charttime only)
-- ==================================================

CREATE TABLE
    `YOUR_PROJECT_ID.abi_aki_v31.chartevents_day1_relaxed`
AS

SELECT ce.*
FROM `YOUR_PROJECT_ID.abi_aki_v31.chartevents` AS ce

INNER JOIN `YOUR_PROJECT_ID.abi_aki_v31.cohort` AS c
    ON ce.stay_id = c.stay_id

WHERE CAST(ce.charttime AS DATETIME)
    BETWEEN CAST(c.intime AS DATETIME)
        AND CAST(c.prediction_time AS DATETIME);


-- ==================================================
-- B. Strict table (charttime + storetime)
-- ==================================================

CREATE TABLE
    `YOUR_PROJECT_ID.abi_aki_v31.chartevents_day1_strict`
AS

SELECT ce.*
FROM `YOUR_PROJECT_ID.abi_aki_v31.chartevents_day1_relaxed` AS ce

INNER JOIN `YOUR_PROJECT_ID.abi_aki_v31.cohort` AS c
    ON ce.stay_id = c.stay_id

WHERE ce.storetime IS NOT NULL

AND CAST(ce.storetime AS DATETIME)
    <= CAST(c.prediction_time AS DATETIME);