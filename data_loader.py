"""
AWS Guardian — Reusable Module: Data Loader

Purpose:
Provide one consistent way for the Flask backend and analysis scripts
to load and validate the Automatic Weather Station dataset.

This module does not run analysis when imported.

Example:
    from data_loader import load_aws_data

    df = load_aws_data()
    print(df.head())
"""

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = BASE_DIR / "iig_bharati.csv"

TIMESTAMP_COLUMN = "obstime"
EXPECTED_SENSOR_COLUMNS = ["tempr", "ap", "ws", "wd", "rh"]


def load_aws_data(
    file_path: str | Path = DEFAULT_DATA_PATH,
    parse_dates: bool = True,
    sort_by_time: bool = True,
) -> pd.DataFrame:
    """
    Load the AWS CSV file and perform basic schema validation.

    Parameters
    ----------
    file_path:
        CSV path. Defaults to iig_bharati.csv beside this module.
    parse_dates:
        Convert the obstime column to pandas datetime values.
    sort_by_time:
        Sort rows chronologically when timestamps are parsed.

    Returns
    -------
    pandas.DataFrame
        A newly loaded DataFrame. The source CSV is never modified.

    Raises
    ------
    FileNotFoundError:
        If the requested CSV does not exist.
    ValueError:
        If timestamps cannot be parsed for all rows.
    KeyError:
        If expected timestamp or sensor columns are missing.
    """
    path = Path(file_path)

    if not path.is_absolute():
        path = BASE_DIR / path

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            f"Expected default location: {DEFAULT_DATA_PATH}"
        )

    df = pd.read_csv(path)

    required_columns = [TIMESTAMP_COLUMN] + EXPECTED_SENSOR_COLUMNS
    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]

    if missing_columns:
        raise KeyError(
            "The dataset is missing required columns: "
            + ", ".join(missing_columns)
        )

    if parse_dates:
        parsed_dates = pd.to_datetime(df[TIMESTAMP_COLUMN], errors="coerce")

        invalid_count = int(parsed_dates.isna().sum())
        if invalid_count:
            raise ValueError(
                f"{invalid_count} timestamp value(s) could not be parsed "
                f"in column '{TIMESTAMP_COLUMN}'. Review the source data "
                "before continuing."
            )

        df[TIMESTAMP_COLUMN] = parsed_dates

        if sort_by_time:
            df = df.sort_values(TIMESTAMP_COLUMN).reset_index(drop=True)

    return df


def get_dataset_summary(df: pd.DataFrame) -> dict:
    """
    Return a compact summary of a dataset already loaded by load_aws_data.
    """
    if TIMESTAMP_COLUMN not in df.columns:
        raise KeyError(f"Missing required column: {TIMESTAMP_COLUMN}")

    timestamps = pd.to_datetime(df[TIMESTAMP_COLUMN], errors="coerce")
    valid_timestamps = timestamps.dropna().sort_values()
    intervals = valid_timestamps.diff().dropna()

    most_common_interval = (
        str(intervals[intervals > pd.Timedelta(0)].mode().iloc[0])
        if not intervals.empty and not intervals[intervals > pd.Timedelta(0)].empty
        else None
    )

    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "start_time": (
            str(valid_timestamps.min()) if not valid_timestamps.empty else None
        ),
        "end_time": (
            str(valid_timestamps.max()) if not valid_timestamps.empty else None
        ),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_timestamps": int(timestamps.duplicated().sum()),
        "most_common_interval": most_common_interval,
    }
