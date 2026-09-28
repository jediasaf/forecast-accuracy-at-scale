"""End to end: load M5, forecast, score, and report what MAPE had to drop.

    python -m fas.pipeline                          # full 1,941 days
    python -m fas.pipeline --day-limit 200          # the same code, in seconds
    python -m fas.pipeline --source parquet --path gs://bucket/daily_demand
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from fas import data, metrics
from fas.baselines import add_baseline

# Raw M5 release directory. Defaults to the sibling project's cache so the
# 2.1GB download is not repeated; override with --m5-dir.
M5_DIR = Path("~/Downloads/Projects/ask-the-forecast/.m5cache/m5/datasets").expanduser()


def session(app: str = "forecast-accuracy-at-scale") -> SparkSession:
    return (
        SparkSession.builder.appName(app)
        .config("spark.sql.shuffle.partitions", "32")
        .config("spark.driver.memory", "6g")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )


def run(
    source: str = "m5",
    path: str | None = None,
    out: Path = Path("out"),
    baseline: str = "seasonal_naive",
    m5_dir: Path = M5_DIR,
    day_limit: int | None = None,
) -> dict:
    spark = session()
    spark.sparkContext.setLogLevel("ERROR")

    if source == "parquet":
        raw = data.read_parquet(spark, path)
    else:
        raw = data.read_m5(spark, m5_dir, day_limit=day_limit)

    # M5 is already dense: a cell exists per series per day, so the zeros are
    # real observations rather than missing rows. No gap filling is needed, and
    # that is exactly why the intermittency is visible at all.
    scored = add_baseline(raw, kind=baseline).cache()

    # --- the headline, three ways -----------------------------------------
    portfolio = metrics.aggregate(scored).collect()[0].asDict()
    by_store = metrics.aggregate(scored, "store_id")
    by_series = metrics.aggregate(scored, "store_id", "item_id").cache()

    # A mean of per-series WAPEs is not the portfolio WAPE. Reporting both is
    # the cheapest way to make the aggregation-order point concrete.
    mean_of_series = by_series.agg(F.avg("wape").alias("v")).collect()[0]["v"]

    # --- what MAPE had to drop, and whether those series forecast worse ----
    # Take only the zero-period columns from the intermittency frame: it also
    # carries a units column, and keeping both makes every later reference to
    # units ambiguous.
    inter = metrics.intermittency(scored, "store_id", "item_id").select(
        "store_id", "item_id", "zero_periods", "zero_share"
    )
    joined = by_series.join(inter, on=["store_id", "item_id"])

    def _group(frame) -> dict:
        row = frame.agg(
            (F.sum("sum_abs_error") / F.sum("sum_abs_actual")).alias("wape"),
            F.count(F.lit(1)).alias("series"),
            F.sum("units").alias("units"),
        ).collect()[0]
        return {"wape": row["wape"], "series": row["series"], "units": row["units"]}

    summary = {
        "baseline": baseline,
        "day_limit": day_limit,
        "rows_scored": portfolio["rows"],
        "series": by_series.count(),
        "portfolio_wape": portfolio["wape"],
        "portfolio_bias": portfolio["bias"],
        "mape_rows": portfolio["mape_rows"],
        "rows_dropped_by_mape": portfolio["rows_dropped_by_mape"],
        "pct_rows_dropped_by_mape": portfolio["pct_rows_dropped_by_mape"],
        "mape_over_surviving_rows": portfolio["mape"],
        "mean_of_per_series_wape": mean_of_series,
        "intermittent": _group(joined.filter(F.col("zero_periods") > 0)),
        "always_selling": _group(joined.filter(F.col("zero_periods") == 0)),
    }

    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    by_store.coalesce(1).write.mode("overwrite").json(str(out / "by_store"))

    spark.stop()
    return summary


def report(s: dict) -> str:
    pct = s["pct_rows_dropped_by_mape"] or 0.0
    i, a = s["intermittent"], s["always_selling"]
    lines = [
        "",
        f"  rows scored               {s['rows_scored']:,}",
        f"  series                    {s['series']:,}",
        f"  portfolio WAPE            {s['portfolio_wape']:.3f}",
        f"  portfolio bias            {s['portfolio_bias']:+.3f}",
        "",
        f"  MAPE could score          {s['mape_rows']:,} rows",
        f"  MAPE had to drop          {s['rows_dropped_by_mape']:,} rows ({pct:.1%})",
        "",
        f"  mean of per-series WAPE   {s['mean_of_per_series_wape']:.3f}"
        "    <- not the portfolio WAPE",
        "",
        f"  series with any zero day  {i['series']:,}   WAPE {i['wape']:.3f}",
        f"  series selling every day  {a['series']:,}   WAPE "
        + (f"{a['wape']:.3f}" if a["wape"] is not None else "n/a"),
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=("m5", "parquet"), default="m5")
    ap.add_argument("--path", help="Parquet path when --source parquet")
    ap.add_argument("--m5-dir", type=Path, default=M5_DIR)
    ap.add_argument("--day-limit", type=int,
                    help="use only the last N days; CI runs the same code in seconds this way")
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--baseline", default="seasonal_naive",
                    choices=("seasonal_naive", "moving_average"))
    args = ap.parse_args()

    summary = run(args.source, args.path, args.out, args.baseline,
                  m5_dir=args.m5_dir, day_limit=args.day_limit)
    print(report(summary))


if __name__ == "__main__":
    main()
