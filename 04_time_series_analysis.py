"""
AWS Guardian — File 4: Time-Series Analysis

Purpose:
Explore the temporal behaviour of AWS sensor measurements:
- Long-term trend and rolling statistics
- Daily and annual patterns
- Seasonal decomposition (when enough regular observations are available)
- Stationarity checks using ADF and KPSS
- ACF and PACF plots

This script uses the original data and does not modify it.

Run:
    python 04_time_series_analysis.py

Input:
    iig_bharati.csv

Outputs:
    stage4_time_series_summary.csv
    Plots displayed on screen
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose


# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "iig_bharati.csv"
SUMMARY_PATH = BASE_DIR / "stage4_time_series_summary.csv"

TIMESTAMP_COLUMN = "obstime"
SENSOR_COLUMNS = ["tempr", "ap", "ws", "rh"]

# The expected interval is inferred from the data. Seasonal decomposition
# below uses a daily period of 24 only if the inferred interval is hourly.
DAILY_PERIOD = 24
ANALYSIS_SAMPLE_LIMIT = 12000


# ------------------------------------------------------------
# 2. Load and prepare time-indexed data
# ------------------------------------------------------------

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Cannot find {DATA_PATH.name}. Place it beside this script."
    )

df = pd.read_csv(DATA_PATH)

required = [TIMESTAMP_COLUMN] + SENSOR_COLUMNS
missing = [column for column in required if column not in df.columns]
if missing:
    raise KeyError(f"Missing required columns: {missing}")

df[TIMESTAMP_COLUMN] = pd.to_datetime(df[TIMESTAMP_COLUMN], errors="coerce")
df = df.dropna(subset=[TIMESTAMP_COLUMN]).copy()

for column in SENSOR_COLUMNS:
    df[column] = pd.to_numeric(df[column], errors="coerce")

df = (
    df.sort_values(TIMESTAMP_COLUMN)
      .drop_duplicates(subset=TIMESTAMP_COLUMN, keep="first")
      .set_index(TIMESTAMP_COLUMN)
)

print("\n========== TIME-SERIES DATA ==========")
print(f"Rows: {len(df):,}")
print(f"Date range: {df.index.min()} to {df.index.max()}")

# Infer the most common positive sampling interval.
diffs = df.index.to_series().diff().dropna()
positive_diffs = diffs[diffs > pd.Timedelta(0)]
expected_interval = (
    positive_diffs.mode().iloc[0] if not positive_diffs.empty else None
)
print(f"Most common sampling interval: {expected_interval}")


# ------------------------------------------------------------
# 3. Plot raw series and rolling statistics
# ------------------------------------------------------------

summary_rows = []

for column in SENSOR_COLUMNS:
    series = df[column].dropna()

    if series.empty:
        print(f"Skipping {column}: no valid numeric observations.")
        continue

    # A 24-observation rolling window is one day only for hourly data.
    rolling_window = DAILY_PERIOD if expected_interval == pd.Timedelta(hours=1) else 24
    rolling_mean = series.rolling(rolling_window, min_periods=1).mean()
    rolling_std = series.rolling(rolling_window, min_periods=2).std()

    fig, ax = plt.subplots(figsize=(15, 5))
    ax.plot(series.index, series, linewidth=0.55, label="Observed")
    ax.plot(rolling_mean.index, rolling_mean, linewidth=1.2, label="Rolling mean")
    ax.set_title(f"{column}: observed values and rolling mean")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel(column)
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()

    fig, ax = plt.subplots(figsize=(15, 3.5))
    ax.plot(rolling_std.index, rolling_std, linewidth=0.8)
    ax.set_title(f"{column}: rolling standard deviation ({rolling_window} observations)")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Rolling standard deviation")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()

    summary_rows.append({
        "variable": column,
        "count": int(series.count()),
        "mean": float(series.mean()),
        "std": float(series.std()),
        "minimum": float(series.min()),
        "maximum": float(series.max()),
        "rolling_window_observations": rolling_window,
    })


# ------------------------------------------------------------
# 4. Daily and annual pattern exploration
# ------------------------------------------------------------

for column in SENSOR_COLUMNS:
    if column not in df or df[column].notna().sum() == 0:
        continue

    temp = df[[column]].dropna().copy()
    temp["hour"] = temp.index.hour
    temp["month"] = temp.index.month

    hourly_profile = temp.groupby("hour")[column].mean()
    monthly_profile = temp.groupby("month")[column].mean()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    axes[0].plot(hourly_profile.index, hourly_profile.values, marker="o")
    axes[0].set_title(f"{column}: average by hour of day")
    axes[0].set_xlabel("Hour")
    axes[0].set_ylabel(f"Mean {column}")
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].grid(alpha=0.25)

    axes[1].plot(monthly_profile.index, monthly_profile.values, marker="o")
    axes[1].set_title(f"{column}: average by month")
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel(f"Mean {column}")
    axes[1].set_xticks(range(1, 13))
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------
# 5. Stationarity tests: ADF and KPSS
# ------------------------------------------------------------

print("\n========== STATIONARITY TESTS ==========")
print("ADF null hypothesis: the series has a unit root (non-stationary).")
print("KPSS null hypothesis: the series is stationary around a level.")

stationarity_rows = []

for column in SENSOR_COLUMNS:
    series = df[column].dropna()

    # Limit computation time while retaining chronological coverage.
    if len(series) > ANALYSIS_SAMPLE_LIMIT:
        step = max(1, len(series) // ANALYSIS_SAMPLE_LIMIT)
        series = series.iloc[::step]

    series = series.astype(float)

    if len(series) < 30 or series.nunique() < 2:
        print(f"{column}: insufficient variation/data for reliable tests.")
        continue

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            adf_result = adfuller(series, autolag="AIC")
            kpss_result = kpss(series, regression="c", nlags="auto")

        adf_stat, adf_p = adf_result[0], adf_result[1]
        kpss_stat, kpss_p = kpss_result[0], kpss_result[1]

        print(f"\n{column}")
        print(f"ADF statistic: {adf_stat:.5f}, p-value: {adf_p:.5f}")
        print(f"KPSS statistic: {kpss_stat:.5f}, p-value: {kpss_p:.5f}")

        stationarity_rows.append({
            "variable": column,
            "adf_statistic": adf_stat,
            "adf_p_value": adf_p,
            "kpss_statistic": kpss_stat,
            "kpss_p_value": kpss_p,
        })

    except Exception as error:
        print(f"{column}: stationarity test could not be completed: {error}")


# ------------------------------------------------------------
# 6. Seasonal decomposition for hourly data
# ------------------------------------------------------------

print("\n========== SEASONAL DECOMPOSITION ==========")

if expected_interval == pd.Timedelta(hours=1):
    for column in SENSOR_COLUMNS:
        series = df[column].dropna()

        # Decomposition requires at least two complete seasonal cycles.
        if len(series) < 2 * DAILY_PERIOD:
            print(f"{column}: not enough observations for daily decomposition.")
            continue

        # Reindex to an hourly grid so the seasonal period has a consistent
        # meaning. Missing hours remain missing; interpolate only short gaps
        # (up to 2 consecutive hours) for decomposition visualisation.
        hourly = series.resample("h").mean()
        hourly = hourly.interpolate(method="time", limit=2, limit_area="inside")
        hourly = hourly.dropna()

        if len(hourly) < 2 * DAILY_PERIOD:
            print(f"{column}: not enough continuous data after resampling.")
            continue

        try:
            result = seasonal_decompose(
                hourly,
                model="additive",
                period=DAILY_PERIOD,
                extrapolate_trend="freq",
            )
            result.plot()
            plt.suptitle(f"{column}: daily seasonal decomposition", y=1.02)
            plt.tight_layout()
            plt.show()
        except Exception as error:
            print(f"{column}: decomposition failed: {error}")
else:
    print(
        "Daily decomposition skipped because the most common interval "
        "is not exactly one hour."
    )


# ------------------------------------------------------------
# 7. ACF and PACF analysis
# ------------------------------------------------------------

print("\n========== ACF AND PACF ==========")

for column in SENSOR_COLUMNS:
    series = df[column].dropna()

    if len(series) < 50 or series.nunique() < 2:
        print(f"{column}: insufficient data for ACF/PACF.")
        continue

    # Use a bounded recent chronological sample for readable plots.
    series = series.iloc[-min(len(series), 2000):]

    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    plot_acf(series, lags=40, ax=axes[0], zero=False)
    axes[0].set_title(f"{column}: Autocorrelation Function (ACF)")

    plot_pacf(series, lags=40, ax=axes[1], method="ywm", zero=False)
    axes[1].set_title(f"{column}: Partial Autocorrelation Function (PACF)")

    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------
# 8. Save numerical summary
# ------------------------------------------------------------

summary_df = pd.DataFrame(summary_rows)

if stationarity_rows:
    stationarity_df = pd.DataFrame(stationarity_rows)
    summary_df = summary_df.merge(stationarity_df, on="variable", how="left")

summary_df.to_csv(SUMMARY_PATH, index=False)

print("\n========== SUMMARY SAVED ==========")
print(summary_df.to_string(index=False))
print(f"\nSaved: {SUMMARY_PATH.name}")
print("\nFile 4 completed: Time-Series Analysis.")
