-- Query 04: Urine output master | MIMIC-IV v3.1 | GoogleSQL
-- Run dictionary section of 04_outputevents_validation.sql first.

CREATE TABLE `mimic-iv-data-515903.abi_aki_v31.outputevents` AS
SELECT o.subject_id, o.hadm_id, o.stay_id, o.itemid,
       o.charttime, o.storetime, o.value, o.valueuom
FROM `physionet-data.mimiciv_3_1_icu.outputevents` AS o
JOIN `mimic-iv-data-515903.abi_aki_v31.cohort` AS c USING (stay_id)
WHERE o.itemid IN (
    226557, 226558, 226559, 226560, 226561, 226563,
    226564, 226565, 226567, 226584,
    227488, 227489  -- GU irrigant in (subtract in Python), GU irrigant out
)
AND CAST(o.charttime AS DATETIME) BETWEEN CAST(c.intime AS DATETIME)
    AND LEAST(CAST(c.outtime AS DATETIME), CAST(c.horizon_end AS DATETIME));
-- No DISTINCT, unit/value filtering, netting, storetime filtering or clinical exclusions.
-- Invalid/late components are barriers; independent volumes can share a timestamp.
