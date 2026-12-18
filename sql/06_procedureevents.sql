-- Query 06: Procedure events master
-- MIMIC-IV v3.1 | GoogleSQL

CREATE TABLE
    `mimic-iv-data-515903.abi_aki_v31.procedureevents` AS

SELECT
    p.stay_id,
    p.itemid,
    p.starttime,
    p.endtime,
    p.storetime,
    p.value

FROM
    `physionet-data.mimiciv_3_1_icu.procedureevents` AS p

JOIN
    `mimic-iv-data-515903.abi_aki_v31.cohort` AS c
    USING (stay_id)

WHERE p.itemid IN (
    -- Active RRT
    225441, 225802, 225803,
    225805, 225809, 225955,

    -- Invasive ventilation
    225792
)

AND CAST(p.starttime AS DATETIME) BETWEEN
    DATETIME_SUB(
        CAST(c.intime AS DATETIME),
        INTERVAL 168 HOUR
    )
    AND LEAST(
        CAST(c.outtime AS DATETIME),
        CAST(c.horizon_end AS DATETIME)
    )

AND SAFE_CAST(p.value AS FLOAT64) > 0;