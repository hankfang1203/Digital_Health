-- Query 05: Input events master | MIMIC-IV v3.1 | GoogleSQL

CREATE TABLE `mimic-iv-data-515903.abi_aki_v31.inputevents` AS
SELECT i.subject_id, i.hadm_id, i.stay_id, i.itemid,
       i.starttime, i.endtime, i.storetime,
       i.amount, i.amountuom, i.statusdescription
FROM `physionet-data.mimiciv_3_1_icu.inputevents` i
JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` c USING (stay_id)
WHERE CAST(i.starttime AS DATETIME) BETWEEN
    DATETIME_SUB(CAST(c.intime AS DATETIME), INTERVAL 168 HOUR)
    AND LEAST(CAST(c.outtime AS DATETIME), CAST(c.horizon_end AS DATETIME))
  AND SAFE_CAST(i.amount AS FLOAT64) > 0
  -- pandas .ne('Rewritten') also retains missing status.
  AND i.statusdescription IS DISTINCT FROM 'Rewritten';
-- Do not filter endtime or storetime at extraction. Apply strict first-day
-- availability and completed-fluid conditions in Python; label RRT by starttime.
