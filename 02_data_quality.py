"""
AWS Guardian — File 2: Data Quality Assessment

Purpose:
Identify missing values, duplicate records/timestamps, irregular timestamp
intervals, and potentially invalid sensor readings.

This script does not modify the original dataset or automatically delete,
replace, or interpolate any observations.

Run:
    python 02_data_quality.py

Required input in the same folder:
    iig_bharati.csv

Generated outputs:
    stage2_quality_summary.csv
    stage2_flagged_records.csv
    stage2_timestamp_gaps.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "iig_bharati.csv"

SUMMARY_PATH = BASE_DIR / "stage2_quality_summary.csv"
FLAGGED_PATH = BASE_DIR / "stage2_flagged_records.csv"
GAPS_PATH = BASE_DIR / "stage2_timestamp_gaps.csv"

TIMESTAMP_COLUMN = "obstime"

# The dataset is expected to be mostly hourly. We infer the most common
# interval from the timestamps instead of assuming every interval is hourly.
# Physical checks below are conservative screening checks, not a substitute
# for the station's documented sensor specifications.


# ------------------------------------------------------------
# 2. Load data and validate required columns
# ------------------------------------------------------------

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Cannot find {DATA_PATH.name}. "
        "Place iig_bharati.csv in the same folder as this script."
    )

raw_df = pd.read_csv(DATA_PATH)

if TIMESTAMP_COLUMN not in raw_df.columns:
    raise KeyError(f"Required column '{TIMESTAMP_COLUMN}' was not found.")

df = raw_df.copy()
df[TIMESTAMP_COLUMN] = pd.to_datetime(
    df[TIMESTAMP_COLUMN],
    errors="coerce"
)

print("\n========== DATA QUALITY ASSESSMENT ==========")
print(f"Original rows: {len(df):,}")
print(f"Original columns: {len(df.columns)}")


# ------------------------------------------------------------
# 3. Missing-value assessment
# ------------------------------------------------------------

missing_counts = df.isna().sum()
missing_percentages = (missing_counts / len(df) * 100) if len(df) else missing_counts

missing_report = pd.DataFrame({
    "column": missing_counts.index,
    "missing_count": missing_counts.values,
    "missing_percentage": missing_percentages.values,
})

print("\n========== MISSING VALUES ==========")
print(missing_report.to_string(index=False))


# ------------------------------------------------------------
# 4. Duplicate-row and duplicate-timestamp assessment
# ------------------------------------------------------------

duplicate_row_count = int(raw_df.duplicated().sum())

valid_timestamp_df = df.dropna(subset=[TIMESTAMP_COLUMN]).copy()

duplicate_timestamp_mask = valid_timestamp_df[TIMESTAMP_COLUMN].duplicated(
    keep=False
)
duplicate_timestamp_count = int(
    valid_timestamp_df[TIMESTAMP_COLUMN].duplicated().sum()
)

print("\n========== DUPLICATES ==========")
print(f"Completely duplicated rows: {duplicate_row_count}")
print(f"Repeated timestamp rows (additional occurrences): {duplicate_timestamp_count}")

if duplicate_timestamp_mask.any():
    print("\nExamples of repeated timestamps:")
    print(
        valid_timestamp_df.loc[duplicate_timestamp_mask]
        .sort_values(TIMESTAMP_COLUMN)
        .head(20)
        .to_string(index=False)
    )


# ------------------------------------------------------------
# 5. Timestamp interval and gap assessment
# ------------------------------------------------------------

valid_timestamp_df = valid_timestamp_df.sort_values(TIMESTAMP_COLUMN)
time_diffs = valid_timestamp_df[TIMESTAMP_COLUMN].diff()

positive_diffs = time_diffs[time_diffs > pd.Timedelta(0)]
expected_interval = positive_diffs.mode().iloc[0] if not positive_diffs.empty else None

gap_records = []

if expected_interval is not None:
    for position in range(1, len(valid_timestamp_df)):
        previous_time = valid_timestamp_df.iloc[position - 1][TIMESTAMP_COLUMN]
        current_time = valid_timestamp_df.iloc[position][TIMESTAMP_COLUMN]
        actual_interval = current_time - previous_time

        if actual_interval > expected_interval:
            missing_intervals = max(
                int(actual_interval / expected_interval) - 1,
                0
            )
            gap_records.append({
                "previous_timestamp": previous_time,
                "next_timestamp": current_time,
                "actual_interval": actual_interval,
                "expected_interval": expected_interval,
                "estimated_missing_intervals": missing_intervals,
            })

gaps_df = pd.DataFrame(gap_records)

print("\n========== TIMESTAMP GAPS ==========")
print(f"Most common positive interval: {expected_interval}")
print(f"Number of intervals larger than expected: {len(gaps_df)}")

if not gaps_df.empty:
    print("\nLargest gaps:")
    print(
        gaps_df.sort_values(
            "actual_interval",
            ascending=False
        ).head(15).to_string(index=False)
    )
else:
    print("No gaps larger than the inferred interval were detected.")


# ------------------------------------------------------------
# 6. Conservative sensor-value screening
# ------------------------------------------------------------

# These checks flag clearly suspicious values. They do not claim that every
# flagged value is a confirmed sensor failure.
flagged = pd.DataFrame(index=df.index)
flagged["obstime"] = df[TIMESTAMP_COLUMN]

numeric_columns = [
    column for column in ["tempr", "ap", "ws", "wd", "rh"]
    if column in df.columns
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Negative wind speed is physically invalid.
if "ws" in df.columns:
    flagged["negative_wind_speed"] = df["ws"] < 0

# The source does not document the humidity units/range (and contains values
# around 0.01), so do not apply a percentage limit until verified.

# Wind direction convention should be confirmed from the dataset documentation.
# This check assumes degrees in the common 0–360 representation.
if "wd" in df.columns:
    flagged["wind_direction_outside_0_360"] = (
        (df["wd"] < 0) | (df["wd"] > 360)
    )

# A zero or negative atmospheric pressure may indicate a data problem.
# No upper pressure threshold is imposed without station-specific documentation.
if "ap" in df.columns:
    flagged["non_positive_atmospheric_pressure"] = df["ap"] <= 0

# Preserve missing values as a separate issue rather than calling them
# physically invalid.
for column in numeric_columns:
    flagged[f"{column}_missing_or_non_numeric"] = df[column].isna()

flag_columns = [column for column in flagged.columns if column != "obstime"]

if flag_columns:
    flagged["any_quality_flag"] = flagged[flag_columns].fillna(False).any(axis=1)
else:
    flagged["any_quality_flag"] = False

flagged_records = flagged.loc[flagged["any_quality_flag"]].copy()

print("\n========== SENSOR VALUE SCREENING ==========")
for column in flag_columns:
    print(f"{column}: {int(flagged[column].fillna(False).sum())}")

print(f"\nRows with one or more screening flags: {len(flagged_records):,}")


# ------------------------------------------------------------
# 7. Build and save quality summary
# ------------------------------------------------------------

summary_items = [
    ("original_rows", int(len(raw_df))),
    ("original_columns", int(raw_df.shape[1])),
    ("unparseable_timestamps", int(df[TIMESTAMP_COLUMN].isna().sum())),
    ("completely_duplicated_rows", duplicate_row_count),
    ("repeated_timestamp_rows_additional_occurrences", duplicate_timestamp_count),
    ("inferred_expected_interval", str(expected_interval)),
    ("detected_timestamp_gaps", int(len(gaps_df))),
    (
        "estimated_missing_intervals_from_gaps",
        int(gaps_df["estimated_missing_intervals"].sum())
        if not gaps_df.empty else 0
    ),
    ("rows_with_one_or_more_value_flags", int(len(flagged_records))),
    ("columns_with_missing_values", int((missing_counts > 0).sum())),
    ("total_missing_cells", int(missing_counts.sum())),
]

summary_df = pd.DataFrame(summary_items, columns=["quality_check", "result"])

summary_df.to_csv(SUMMARY_PATH, index=False)
flagged_records.to_csv(FLAGGED_PATH, index=False)
gaps_df.to_csv(GAPS_PATH, index=False)

print("\n========== QUALITY SUMMARY ==========")
print(summary_df.to_string(index=False))

print("\nGenerated files:")
print(f"- {SUMMARY_PATH.name}")
print(f"- {FLAGGED_PATH.name}")
print(f"- {GAPS_PATH.name}")

print("\nStage 2 completed.")
print("Note: flagged readings require investigation; they are not automatically confirmed sensor failures.")
