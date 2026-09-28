# Forecast accuracy at scale — the aggregation decides the answer

A PySpark and BigQuery pipeline that scores demand forecasts over the Walmart
M5 data, and measures a specific way that forecast reporting misleads:

> **MAPE is undefined wherever the actual is zero. The usual fix is to drop
> those rows. On intermittent demand that removes exactly the series that
> forecast worst, so reported accuracy improves because the hard cases left the
> denominator.**

This is not a hypothetical. On a 200-day window of M5, a seasonal-naive
baseline scored per row:

| | |
|---|---|
| rows scored | **5,884,570** |
| series | 30,490 |
| **rows MAPE could score** | **2,445,555** |
| **rows MAPE had to drop** | **3,439,015 (58.4%)** |
| portfolio WAPE | 0.893 |
| portfolio bias | −0.004 |

**More than half the data is invisible to MAPE.** And the rows it keeps are not
a random half:

| | series | WAPE |
|---|---|---|
| sold on every single day | **6** | **0.318** |
| had at least one zero day | 30,484 | 0.895 |

Six series out of 30,490 are clean enough for a per-row percentage error to be
defined everywhere, and those six forecast nearly **three times better** than
the rest. A MAPE-based report on this portfolio is measuring the easiest
0.02% of it.

### The second trap, in the same run

| | |
|---|---|
| portfolio WAPE | 0.893 |
| **mean of per-series WAPE** | **1.315** |

Both are "the WAPE". They differ by 47% because one divides a sum by a sum and
the other averages an average, giving a series that sold three units the same
weight as one that sold thirty thousand. Neither is wrong; reporting one and
calling it the other is.

## What runs where, and why

**BigQuery does the wide reduction.** M5 ships wide: one row per series, one
column per day, `d_1` to `d_1941`. The reshape to long turns 30,490 rows into
about 59 million. It is a pure projection with no cross-row dependency, which
is what a columnar warehouse is fastest at, and it means only the reduced form
crosses the wire. `sql/01_daily_demand.sql`.

**Spark does the per-series work.** Lagged baselines and walk-forward windows
are awkward in SQL and natural in a DataFrame API. The baselines are computed
with window functions partitioned by series, so the work distributes by series
rather than collecting to the driver. `src/fas/baselines.py`.

The two paths share one schema, so `--source parquet` reads what BigQuery
exported and `--source m5` reads the raw files directly. The Spark half does
not know or care which produced its input.

## The leak this design avoids

A moving-average baseline written as `rowsBetween(-window, 0)` includes today's
actual in today's forecast. The error collapses toward zero and the pipeline
reports an excellent model. The window here is `rowsBetween(-window, -1)`, and
`tests/test_metrics.py` asserts that a forecast never sees the value it is
predicting. It is the single easiest way to get a wrong answer that looks right.

## Running it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
export PYTHONPATH=src

.venv/bin/python -m fas.pipeline --day-limit 200        # minutes
.venv/bin/python -m fas.pipeline                        # full 1,941 days
.venv/bin/python -m pytest tests/ -q
```

`--m5-dir` points at an extracted M5 release (`sales_train_evaluation.csv` and
`calendar.csv`). `--day-limit` trims the day columns; the logic is identical
with or without it, which is how CI runs the same code path in seconds.

For the BigQuery path, load those two files into a dataset, run the SQL in
`sql/`, then:

```bash
.venv/bin/python -m fas.pipeline --source parquet --path gs://bucket/daily_demand
```

## Honestly

- **The numbers above came from the local Spark run**, on the window stated.
  The BigQuery SQL expresses the same reduction and is the path this is
  designed for, but the figures published here were not produced by it.
- The baselines are deliberately simple. The subject is measurement, not
  modelling: a clever baseline would make it harder to tell whether a change in
  reported accuracy came from the forecast or from the arithmetic.
- Everything is a backtest over historical data. Nothing here forecasts forward.
- One person wrote both the pipeline and the tests. The tests check the metrics
  against frames small enough to verify by hand, which mitigates that and does
  not eliminate it.

## Data

Walmart M5 competition data, public: 30,490 series across 10 stores, 1,941
days. It is used because it is genuinely intermittent — most series are zero
on most days — which is the condition the whole project is about. Nothing is
simulated.
