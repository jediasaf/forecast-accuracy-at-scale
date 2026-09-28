"""Correctness tests for the metrics and the baselines.

Two things are worth testing here and they are not the same thing:

  1. The arithmetic. WAPE, MAPE and bias are easy to write subtly wrong, and a
     wrong metric is invisible: it still produces a plausible number.
  2. The claims the README makes. The whole project asserts that MAPE drops
     zero-actual rows and that a mean of per-series WAPEs is not the portfolio
     WAPE. Those are testable, so they are tested on frames small enough to
     verify by hand.
"""

from __future__ import annotations

import pytest
from pyspark.sql import SparkSession

from fas import metrics
from fas.baselines import add_baseline, moving_average, seasonal_naive


@pytest.fixture(scope="module")
def spark():
    s = (
        SparkSession.builder.appName("fas-tests")
        .master("local[2]")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    s.sparkContext.setLogLevel("ERROR")
    yield s
    s.stop()


def frame(spark, rows):
    return spark.createDataFrame(rows, "units double, forecast double")


# ------------------------------------------------------------------ arithmetic


def test_wape_is_the_ratio_of_sums(spark):
    # errors 1, 2; actuals 10, 10  ->  3/20
    df = frame(spark, [(10.0, 11.0), (10.0, 8.0)])
    out = metrics.aggregate(df).collect()[0]
    assert out["wape"] == pytest.approx(3 / 20)


def test_bias_is_signed_and_nets_off(spark):
    # +1 and -2 net to -1 over 20 actual
    df = frame(spark, [(10.0, 11.0), (10.0, 8.0)])
    out = metrics.aggregate(df).collect()[0]
    assert out["bias"] == pytest.approx(-1 / 20)


def test_bias_is_zero_when_over_and_under_cancel(spark):
    df = frame(spark, [(10.0, 12.0), (10.0, 8.0)])
    out = metrics.aggregate(df).collect()[0]
    assert out["bias"] == pytest.approx(0.0)
    assert out["wape"] == pytest.approx(4 / 20)


def test_wape_is_null_rather_than_infinite_when_all_actuals_are_zero(spark):
    """Dividing by a zero denominator must not produce inf or a crash."""
    df = frame(spark, [(0.0, 3.0), (0.0, 1.0)])
    out = metrics.aggregate(df).collect()[0]
    assert out["wape"] is None


# ------------------------------------------- the claim the whole project makes


def test_mape_drops_zero_actual_rows_and_says_how_many(spark):
    df = frame(spark, [(10.0, 11.0), (0.0, 4.0), (0.0, 1.0)])
    out = metrics.aggregate(df).collect()[0]
    assert out["rows"] == 3
    assert out["mape_rows"] == 1
    assert out["rows_dropped_by_mape"] == 2
    assert out["pct_rows_dropped_by_mape"] == pytest.approx(2 / 3)


def test_wape_still_counts_the_error_on_a_zero_actual(spark):
    """This is the difference between the two metrics, in one assertion.

    A forecast of 4 against an actual of 0 is a real error. MAPE cannot see it.
    WAPE puts it in the numerator and moves on.
    """
    with_zero = metrics.aggregate(frame(spark, [(10.0, 10.0), (0.0, 4.0)])).collect()[0]
    without = metrics.aggregate(frame(spark, [(10.0, 10.0)])).collect()[0]
    assert without["wape"] == pytest.approx(0.0)
    assert with_zero["wape"] == pytest.approx(4 / 10)


def test_mean_of_group_wapes_is_not_the_portfolio_wape(spark):
    """Averaging an average. A tiny series and a large one, equally weighted by
    a mean, are not equally weighted by the portfolio."""
    rows = [
        ("big", 1000.0, 900.0),     # WAPE 0.10
        ("small", 1.0, 2.0),        # WAPE 1.00
    ]
    df = spark.createDataFrame(rows, "series string, units double, forecast double")
    portfolio = metrics.aggregate(df).collect()[0]["wape"]
    per_series = [r["wape"] for r in metrics.aggregate(df, "series").collect()]
    mean_of_series = sum(per_series) / len(per_series)
    assert portfolio == pytest.approx(101 / 1001)
    assert mean_of_series == pytest.approx(0.55)
    assert mean_of_series > portfolio * 5


# ------------------------------------------------------------------- baselines


def test_seasonal_naive_looks_back_and_never_forward(spark):
    rows = [("A", "X", f"2020-01-{i:02d}", float(i)) for i in range(1, 11)]
    df = spark.createDataFrame(rows, "store_id string, item_id string, d string, units double")
    out = {r["d"]: r["forecast"] for r in seasonal_naive(df, k=7).collect()}
    assert out["2020-01-01"] is None          # nothing to look back to
    assert out["2020-01-08"] == 1.0           # seven days earlier
    assert out["2020-01-10"] == 3.0


def test_moving_average_excludes_today(spark):
    """Including today would leak the actual into its own forecast."""
    rows = [("A", "X", f"2020-01-{i:02d}", float(i)) for i in range(1, 6)]
    df = spark.createDataFrame(rows, "store_id string, item_id string, d string, units double")
    out = {r["d"]: r["forecast"] for r in moving_average(df, window=2).collect()}
    assert out["2020-01-01"] is None
    assert out["2020-01-03"] == pytest.approx(1.5)   # mean of days 1 and 2
    assert out["2020-01-05"] == pytest.approx(3.5)   # mean of days 3 and 4


def test_add_baseline_drops_the_unforecastable_warm_up_rows(spark):
    rows = [("A", "X", f"2020-01-{i:02d}", float(i)) for i in range(1, 11)]
    df = spark.createDataFrame(rows, "store_id string, item_id string, d string, units double")
    assert add_baseline(df, "seasonal_naive", k=7).count() == 3
