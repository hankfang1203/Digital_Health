-- ==================================================
-- Query 02: Chart events validation
-- ==================================================


-- ==================================================
-- 1. Overall extraction statistics
-- ==================================================

SELECT
    COUNT(*) AS total_observations,
    COUNT(DISTINCT stay_id) AS unique_stays,
    COUNT(DISTINCT itemid) AS unique_itemids
FROM `YOUR_PROJECT_ID.abi_aki_v31.chartevents`;


-- ==================================================
-- 2. Compare strict and relaxed table sizes
-- ==================================================

SELECT
    'Relaxed' AS version,
    COUNT(*) AS observations
FROM `YOUR_PROJECT_ID.abi_aki_v31.chartevents_day1_relaxed`

UNION ALL

SELECT
    'Strict',
    COUNT(*)
FROM `YOUR_PROJECT_ID.abi_aki_v31.chartevents_day1_strict`;


-- ==================================================
-- 3. Measurement unit distribution
-- ==================================================

SELECT
    itemid,
    valueuom,
    COUNT(*) AS observations
FROM `YOUR_PROJECT_ID.abi_aki_v31.chartevents`
GROUP BY itemid, valueuom
ORDER BY itemid;


-- ==================================================
-- 4. Subsequent validation query
-- ==================================================

-- Paste the next complete validation query here.