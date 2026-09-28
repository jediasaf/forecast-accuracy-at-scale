"""Getting the data in: raw M5 from disk, or the same shape out of BigQuery.

Two paths, one schema. Both produce:

    store_id  string     item_id   string
    d         date       units     double

**Why M5.** The Walmart M5 competition data is public, and it is the right size
for the question: 30,490 series over 1,941 days is roughly 59 million
observations once unpivoted. It is also genuinely intermittent - most
series are zero on most days - which is the condition under which per-row
percentage error breaks, and the reason this project exists. Nothing has to be
simulated.

**Why the unpivot is a Spark job and not a pandas one.** M5 ships wide: one row
per series and one column per day, ``d_1`` through ``d_1941``. Reshaping that to
long is the single most expensive step in the pipeline, it is embarrassingly
parallel across series, and it produces more rows than are comfortable in
memory on one machine. ``stack`` distributes it.
"""

from __future__ import annotations

from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

# The two files needed from the M5 release.
SALES = "sales_train_evaluation.csv"
CALENDAR = "calendar.csv"


def read_m5(spark: SparkSession, m5_dir: str | Path, day_limit: int | None = None) -> DataFrame:
    """Unpivot raw M5 into a long daily demand series and attach real dates.

    ``day_limit`` trims the number of day columns, which is how CI runs the
    identical code path in seconds instead of minutes. The logic does not
    change with it.
    """
    m5 = Path(m5_dir)
    sales = spark.read.csv(str(m5 / SALES), header=True, inferSchema=False)
    calendar = spark.read.csv(str(m5 / CALENDAR), header=True, inferSchema=False)

    day_cols = [c for c in sales.columns if c.startswith("d_")]
    day_cols.sort(key=lambda c: int(c.split("_")[1]))
    if day_limit:
        day_cols = day_cols[-day_limit:]

    # stack(n, 'd_1', d_1, 'd_2', d_2, ...) -> two columns, n rows per input row.
    pairs = ", ".join(f"'{c}', `{c}`" for c in day_cols)
    long = sales.select(
        F.col("store_id"),
        F.col("item_id"),
        F.expr(f"stack({len(day_cols)}, {pairs}) as (d_label, units)"),
    ).withColumn("units", F.col("units").cast("double"))

    # This M5 release ships calendar.csv without the d_N label column: the rows
    # are simply in day order from 2011-01-29. Deriving the label from the row
    # index is what joins the two files. monotonically_increasing_id is not
    # dense, so row_number over the file order is used instead.
    cal = calendar.select(
        F.concat(
            F.lit("d_"),
            F.row_number().over(Window.orderBy(F.monotonically_increasing_id())),
        ).alias("d_label"),
        F.to_date("date").alias("d"),
    )

    return long.join(F.broadcast(cal), on="d_label", how="inner").select(
        "store_id", "item_id", "d", "units"
    )


def read_parquet(spark: SparkSession, path: str) -> DataFrame:
    """The BigQuery path: read what ``sql/02_export_parquet.sql`` exported."""
    return spark.read.parquet(path).withColumn("d", F.to_date("d"))
