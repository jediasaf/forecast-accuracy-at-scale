"""Baseline forecasts, computed per series with window functions.

These are the forecasts everything else is measured against. They are
deliberately simple, because the subject of this project is measurement, not
modelling: if a baseline were clever it would be harder to tell whether a
change in reported accuracy came from the forecast or from the arithmetic.

    seasonal_naive(k)  the value k periods ago (k=7 for weekly seasonality)
    moving_average(w)  the mean of the previous w periods, excluding today

Both are computed with Spark window functions partitioned by series, so the
work distributes by series rather than collecting anything to the driver. Both
look strictly backwards: the window is bounded to end at the row BEFORE the
current one, so no forecast can see the actual it is trying to predict. That is
the one thing in this file worth checking carefully, and the tests check it.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

SERIES = ("store_id", "item_id")
TIME = "d"


def _series_window() -> Window:
    return Window.partitionBy(*SERIES).orderBy(TIME)


def seasonal_naive(df: DataFrame, k: int = 7) -> DataFrame:
    """Forecast = the actual k periods ago. Leaks nothing: lag only looks back."""
    w = _series_window()
    return df.withColumn("forecast", F.lag("units", k).over(w))


def moving_average(df: DataFrame, window: int = 28) -> DataFrame:
    """Forecast = mean of the previous ``window`` periods, today excluded.

    ``rowsBetween(-window, -1)`` is what excludes today. Using ``-window, 0``
    would include the actual in its own forecast and make the error collapse
    toward zero, which is the classic leak in this kind of pipeline.
    """
    w = _series_window().rowsBetween(-window, -1)
    return df.withColumn("forecast", F.avg("units").over(w))


def add_baseline(df: DataFrame, kind: str = "seasonal_naive", **kwargs) -> DataFrame:
    """Attach a forecast column and drop the warm-up rows it cannot cover."""
    if kind == "seasonal_naive":
        out = seasonal_naive(df, **kwargs)
    elif kind == "moving_average":
        out = moving_average(df, **kwargs)
    else:
        raise ValueError(f"unknown baseline {kind!r}")
    # Rows before the window fills have no forecast. Scoring them as zero would
    # invent an error that the method never made.
    return out.filter(F.col("forecast").isNotNull())
