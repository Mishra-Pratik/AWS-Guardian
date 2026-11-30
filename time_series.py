"""Time-series analysis utilities for AWS Guardian."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tools.sm_exceptions import InterpolationWarning


def infer_sampling_interval(timestamps: pd.Series) -> pd.Timedelta | None:
    """Infer the median positive interval between valid timestamps."""
    times = pd.to_datetime(timestamps, errors="coerce").dropna().sort_values()
    differences = times.diff().dropna()
    differences = differences[differences > pd.Timedelta(0)]
    if differences.empty:
        return None
    return differences.median()


def stationarity_tests(series: pd.Series) -> dict:
    """Run ADF and KPSS tests on a finite numeric series."""
    values = pd.to_numeric(series, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    if len(values) < 20 or values.nunique() < 2:
        return {
            "adf_statistic": np.nan,
            "adf_p_value": np.nan,
            "kpss_statistic": np.nan,
            "kpss_p_value": np.nan,
            "note": "Insufficient observations or variation for reliable tests.",
        }

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            warnings.simplefilter("ignore", InterpolationWarning)
            adf_result = adfuller(values, autolag="AIC")
            kpss_result = kpss(values, regression="c", nlags="auto")
        return {
            "adf_statistic": float(adf_result[0]),
            "adf_p_value": float(adf_result[1]),
            "kpss_statistic": float(kpss_result[0]),
            "kpss_p_value": float(kpss_result[1]),
            "note": "",
        }
    except (ValueError, np.linalg.LinAlgError) as exc:
        return {
            "adf_statistic": np.nan,
            "adf_p_value": np.nan,
            "kpss_statistic": np.nan,
            "kpss_p_value": np.nan,
            "note": str(exc),
        }


def create_time_series_features(
    df: pd.DataFrame,
    sensor_columns: tuple[str, ...] = ("tempr", "ap", "ws", "rh"),
    rolling_window: int = 24,
) -> pd.DataFrame:
    """Create rolling statistics for each sensor, preserving original rows."""
    if "obstime" not in df.columns:
        raise ValueError("DataFrame must contain an 'obstime' column.")
    if rolling_window < 2:
        raise ValueError("rolling_window must be at least 2.")

    result = df.copy()
    result["obstime"] = pd.to_datetime(result["obstime"], errors="coerce")
    result = result.sort_values("obstime")

    for column in sensor_columns:
        if column not in result.columns:
            raise ValueError(f"Missing sensor column: {column}")
        values = pd.to_numeric(result[column], errors="coerce")
        rolling = values.rolling(rolling_window, min_periods=2)
        result[f"{column}_rolling_mean"] = rolling.mean()
        result[f"{column}_rolling_std"] = rolling.std()
        result[f"{column}_change"] = values.diff()

    return result


def analyse_sensor_series(
    df: pd.DataFrame,
    sensor_columns: tuple[str, ...] = ("tempr", "ap", "ws", "rh"),
) -> pd.DataFrame:
    """Return descriptive statistics and stationarity test results."""
    rows = []
    for column in sensor_columns:
        if column not in df.columns:
            continue
        values = pd.to_numeric(df[column], errors="coerce").dropna()
        tests = stationarity_tests(values)
        rows.append({
            "sensor": column,
            "count": int(values.count()),
            "mean": values.mean(),
            "std": values.std(),
            "minimum": values.min(),
            "maximum": values.max(),
            **tests,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print("time_series.py is a reusable module.")
    print("Import its functions from another project file.")
