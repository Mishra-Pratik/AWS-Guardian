"""Feature engineering utilities for AWS Guardian."""

from __future__ import annotations

import numpy as np
import pandas as pd

MODEL_FEATURE_COLUMNS = [
    "tempr", "ap", "ws", "rh", "wd_sin", "wd_cos",
    "hour_sin", "hour_cos", "day_of_year_sin", "day_of_year_cos",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add time and circular wind-direction features without changing input.

    Expected columns: obstime, tempr, ap, ws, wd, rh.
    The original wind-direction column is retained for reporting; its sine and
    cosine representation is used for modelling because direction is circular.
    """
    required = {"obstime", "tempr", "ap", "ws", "wd", "rh"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    result = df.copy()
    result["obstime"] = pd.to_datetime(result["obstime"], errors="coerce")

    for column in ["tempr", "ap", "ws", "wd", "rh"]:
        result[column] = pd.to_numeric(result[column], errors="coerce")

    radians = np.deg2rad(result["wd"] % 360)
    result["wd_sin"] = np.sin(radians)
    result["wd_cos"] = np.cos(radians)

    hour = result["obstime"].dt.hour
    day_of_year = result["obstime"].dt.dayofyear
    day_of_week = result["obstime"].dt.dayofweek

    result["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    result["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    result["day_of_year_sin"] = np.sin(2 * np.pi * (day_of_year - 1) / 365.25)
    result["day_of_year_cos"] = np.cos(2 * np.pi * (day_of_year - 1) / 365.25)
    result["day_of_week_sin"] = np.sin(2 * np.pi * day_of_week / 7)
    result["day_of_week_cos"] = np.cos(2 * np.pi * day_of_week / 7)

    return result


if __name__ == "__main__":
    print("feature_engineering.py is a reusable module.")
    print("Import engineer_features(df) from another project file.")
