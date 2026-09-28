"""Forecast accuracy metrics, and the aggregation choice that decides them.

The point of this module is one finding, reproduced at scale:

    MAPE is undefined wherever the actual is zero. The usual fix is to drop
    those rows. On intermittent demand that silently removes exactly the series
    that forecast worst, so the reported accuracy improves because the hard
    cases left the denominator.

WAPE has no such hole: it divides one sum by another, so a zero actual
contributes to the numerator through its absolute error and contributes nothing
to the denominator without removing the row.

Definitions used here, all on a set of (actual, forecast) pairs:

    WAPE = sum|A - F| / sum|A|          weighted, defined when sum|A| > 0
    MAPE = mean(|A - F| / |A|)          per-row, UNDEFINED where A = 0
    Bias = sum(F - A) / sum|A|          signed, positive means over-forecast

Everything is computed by aggregation, never by averaging an average: a mean of
per-store WAPEs is not the portfolio WAPE, and the difference is not small when
store volumes differ by orders of magnitude.
"""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

# Columns every function here expects.
ACTUAL = "units"
FORECAST = "forecast"


def with_errors(df: DataFrame) -> DataFrame:
    """Attach the per-row terms every metric is built from."""
    return (
        df.withColumn("abs_error", F.abs(F.col(FORECAST) - F.col(ACTUAL)))
        .withColumn("signed_error", F.col(FORECAST) - F.col(ACTUAL))
        .withColumn("abs_actual", F.abs(F.col(ACTUAL)))
        # A row is only usable by MAPE if its actual is non-zero. Keeping this
        # as a column rather than a filter is what lets us count what MAPE drops.
        .withColumn("mape_defined", F.col(ACTUAL) != 0)
        .withColumn(
            "ape",
            F.when(F.col(ACTUAL) != 0, F.col("abs_error") / F.abs(F.col(ACTUAL))),
        )
    )


def aggregate(df: DataFrame, *grain: str) -> DataFrame:
    """Compute WAPE, MAPE and bias at one grain.

    Pass no grain for the portfolio total. The returned frame carries the row
    counts alongside the metrics, because the gap between ``rows`` and
    ``mape_rows`` is the whole argument of this project.
    """
    errors = with_errors(df)
    grouped = errors.groupBy(*grain) if grain else errors.groupBy()

    agg = grouped.agg(
        F.count(F.lit(1)).alias("rows"),
        F.sum(F.col("mape_defined").cast("int")).alias("mape_rows"),
        F.sum("abs_error").alias("sum_abs_error"),
        F.sum("abs_actual").alias("sum_abs_actual"),
        F.sum("signed_error").alias("sum_signed_error"),
        F.avg("ape").alias("mape_raw"),
        F.sum(ACTUAL).alias("units"),
    )

    return (
        agg.withColumn(
            "wape",
            F.when(F.col("sum_abs_actual") > 0,
                   F.col("sum_abs_error") / F.col("sum_abs_actual")),
        )
        .withColumn(
            "bias",
            F.when(F.col("sum_abs_actual") > 0,
                   F.col("sum_signed_error") / F.col("sum_abs_actual")),
        )
        .withColumn("mape", F.col("mape_raw"))
        # The share of rows MAPE had to throw away to be computable at all.
        .withColumn(
            "rows_dropped_by_mape",
            F.col("rows") - F.col("mape_rows"),
        )
        .withColumn(
            "pct_rows_dropped_by_mape",
            F.when(F.col("rows") > 0,
                   (F.col("rows") - F.col("mape_rows")) / F.col("rows")),
        )
        .drop("mape_raw")
    )


def intermittency(df: DataFrame, *grain: str) -> DataFrame:
    """Share of zero-demand periods per series: the driver of the whole effect.

    A series that is zero on most days is 'intermittent'. These are ordinary in
    retail and spare parts, and they are where per-row percentage errors break.
    """
    errors = with_errors(df)
    return errors.groupBy(*grain).agg(
        F.count(F.lit(1)).alias("periods"),
        F.sum((F.col(ACTUAL) == 0).cast("int")).alias("zero_periods"),
        (F.sum((F.col(ACTUAL) == 0).cast("int")) / F.count(F.lit(1))).alias("zero_share"),
        F.sum(ACTUAL).alias("units"),
    )
