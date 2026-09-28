-- Reduce raw M5 sales to a long daily demand series, in the warehouse.
--
-- M5 ships wide: one row per series, one column per day, d_1 through d_1941.
-- Loaded into BigQuery as-is, the reshape to long is an UNPIVOT, and it is the
-- single widest operation in the pipeline: 30,490 rows become about 59 million.
--
-- Doing it here rather than in Spark is deliberate. The reshape is a pure
-- projection with no cross-row dependency, which is exactly what a columnar
-- warehouse is fastest at, and it means only the reduced form crosses the wire.
-- Spark then does the per-series work that follows - lagged baselines,
-- walk-forward windows - which is awkward in SQL and natural in a DataFrame API.
--
-- Parameters: @project, @dataset. Load sales_train_evaluation.csv and
-- calendar.csv into that dataset first; see README.

WITH long AS (
  SELECT
    store_id,
    item_id,
    CAST(REGEXP_EXTRACT(day_label, r'^d_(\d+)$') AS INT64) AS day_index,
    units
  FROM `@project.@dataset.sales_train_evaluation`
  UNPIVOT (units FOR day_label IN (d_1, d_2 /* ..., d_1941 */))
),

-- This M5 release ships calendar.csv without the d_N label, so the day index
-- is the row order from the first date. Deriving it here keeps the join honest
-- rather than assuming the two files are already aligned.
cal AS (
  SELECT
    ROW_NUMBER() OVER (ORDER BY date) AS day_index,
    date
  FROM `@project.@dataset.calendar`
)

SELECT
  l.store_id,
  l.item_id,
  c.date AS d,
  CAST(l.units AS FLOAT64) AS units
FROM long AS l
JOIN cal AS c USING (day_index);
