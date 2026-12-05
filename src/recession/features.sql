-- Monthly feature table, built from the raw tables fred_raw(series, date, value) and spx_daily(date, close).
-- One row per month. Definitions and publication lags: docs/preregistration.md.
-- Every window below looks back only, except the target (which looks forward by construction).

-- 1. One row per month, one column per series (monthly averages; FRED monthly series have one value a month).
CREATE OR REPLACE TABLE monthly AS
WITH fred AS (
    SELECT date_trunc('month', date) AS month, series, avg(value) AS value
    FROM fred_raw GROUP BY ALL
),
wide AS (
    PIVOT fred ON series IN ('GS10', 'TB3MS', 'BAA', 'FEDFUNDS', 'UNRATE', 'PAYEMS', 'INDPRO', 'PERMIT', 'USREC')
    USING first(value) GROUP BY month
),
spx AS (  -- last close of the month
    SELECT date_trunc('month', date) AS month, arg_max(close, date) AS spx
    FROM spx_daily GROUP BY ALL
),
calendar AS (  -- every month from the first observation to the last, so ROWS windows count months
    SELECT CAST(m AS DATE) AS month
    FROM range((SELECT min(month) FROM wide), (SELECT max(month) FROM wide) + INTERVAL 1 MONTH,
               INTERVAL 1 MONTH) t(m)
)
SELECT c.month, w.GS10, w.TB3MS, w.BAA, w.FEDFUNDS, w.UNRATE, w.PAYEMS, w.INDPRO, w.PERMIT, w.USREC, s.spx
FROM calendar c
LEFT JOIN wide w ON w.month = c.month
LEFT JOIN spx s ON s.month = c.month
ORDER BY c.month;

-- 2. Raw transformations (same month), then the publication lag for the macro series.
CREATE OR REPLACE TABLE features AS
WITH step1 AS (
    SELECT *,
        -- >= 2 of 3 months: UNRATE has one unpublished month (2025-10, US government shutdown); earlier history has no gaps
        CASE WHEN count(UNRATE) OVER w3 >= 2 THEN avg(UNRATE) OVER w3 END AS u3
    FROM monthly
    WINDOW w3 AS (ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)
),
step2 AS (
    SELECT *,
        GS10 - TB3MS                                    AS term,
        BAA - GS10                                      AS credit,
        FEDFUNDS - lag(FEDFUNDS, 12) OVER w             AS ff_change,
        ln(spx / lag(spx, 12) OVER w)                   AS stocks,
        CASE WHEN count(u3) OVER prev12 >= 11 THEN u3 - min(u3) OVER prev12 END AS sahm_now,
        ln(PAYEMS / lag(PAYEMS, 6) OVER w)              AS payrolls_now,
        ln(INDPRO / lag(INDPRO, 6) OVER w)              AS indpro_now,
        ln(PERMIT / lag(PERMIT, 12) OVER w)             AS permits_now,
        -- target: any recession month in t+1 .. t+12 (NULL unless all 12 months are known)
        CASE WHEN count(USREC) OVER next12 = 12 THEN max(USREC) OVER next12 END AS y,
        lead(USREC, 12) OVER w                          AS y12
    FROM step1
    WINDOW w AS (ORDER BY month),
           prev12 AS (ORDER BY month ROWS BETWEEN 12 PRECEDING AND 1 PRECEDING),
           next12 AS (ORDER BY month ROWS BETWEEN 1 FOLLOWING AND 12 FOLLOWING)
)
SELECT month, term, credit, ff_change, stocks,
    lag(sahm_now, 1) OVER w     AS sahm,       -- month t-1: month t is published during t+1
    lag(payrolls_now, 1) OVER w AS payrolls,
    lag(indpro_now, 1) OVER w   AS indpro,
    lag(permits_now, 1) OVER w  AS permits,
    USREC AS usrec, y, y12
FROM step2
WINDOW w AS (ORDER BY month)
ORDER BY month;
