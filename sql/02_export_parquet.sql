-- Materialise the daily demand series to GCS as Parquet for Spark to read.
--
-- Parquet rather than CSV because the next stage reads four columns out of
-- ~59 million rows, and columnar storage makes that a projection rather than a
-- full scan. Snappy rather than gzip because Spark can split snappy files and
-- cannot split gzip, so gzip would serialise the read onto a single core.

EXPORT DATA OPTIONS (
  uri         = CONCAT(@gcs_prefix, '/daily_demand/*.parquet'),
  format      = 'PARQUET',
  compression = 'SNAPPY',
  overwrite   = TRUE
) AS
SELECT store_id, item_id, d, units
FROM `@project.@dataset.daily_demand`;
