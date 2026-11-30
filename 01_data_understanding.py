"""
AWS Guardian — File 1: Data Understanding

Project:
AI/ML-Based Intelligent Anomaly Detection and Sensor Health Monitoring
for Automatic Weather Stations.

Purpose:
Explore the original Bharati AWS dataset before cleaning or modelling.

Run from the terminal:
    python 01_data_understanding.py

Required files in the same folder:
    01_data_understanding.py
    iig_bharati.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# 1. Configuration
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "iig_bharati.csv"
PROFILE_PATH = BASE_DIR / "stage1_dataset_profile.csv"

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 140)


# 2. Load the dataset
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Cannot find {DATA_PATH.name}.\n"
        "Place iig_bharati.csv in the same folder as this Python file."
    )

raw_df = pd.read_csv(DATA_PATH)

print("\n========== DATASET OVERVIEW ==========")
print(f"File: {DATA_PATH.name}")
print(f"Rows: {raw_df.shape[0]:,}")
print(f"Columns: {raw_df.shape[1]}")


# 3. Initial inspection
print("\n========== FIRST FIVE RECORDS ==========")
print(raw_df.head())

print("\n========== LAST FIVE RECORDS ==========")
print(raw_df.tail())

print("\n========== COLUMN NAMES ==========")
print(raw_df.columns.tolist())

print("\n========== DATA TYPES AND NON-NULL COUNTS ==========")
raw_df.info()

print("\n========== DESCRIPTIVE STATISTICS ==========")
print(raw_df.describe(include="all").T)


# 4. Parse timestamps in a working copy
if "obstime" not in raw_df.columns:
    raise KeyError("The required timestamp column 'obstime' is missing.")

df = raw_df.copy()
df["obstime"] = pd.to_datetime(df["obstime"], errors="coerce")

invalid_timestamp_count = int(df["obstime"].isna().sum())

print("\n========== TIMESTAMP INSPECTION ==========")
print(f"Unparseable timestamps: {invalid_timestamp_count}")

# Keep the original raw_df unchanged. Rows without valid timestamps
# are excluded only from time-based inspection.
df = (
    df.dropna(subset=["obstime"])
      .sort_values("obstime")
      .reset_index(drop=True)
)

print(f"Valid timestamp rows: {len(df):,}")
if not df.empty:
    print(f"Start: {df['obstime'].min()}")
    print(f"End:   {df['obstime'].max()}")


# 5. Sampling interval
time_diffs = df["obstime"].diff().dropna()

print("\n========== SAMPLING INTERVALS ==========")
if not time_diffs.empty:
    print("Most common intervals:")
    print(time_diffs.value_counts().head(10))
    print(f"\nMedian interval:  {time_diffs.median()}")
    print(f"Minimum interval: {time_diffs.min()}")
    print(f"Maximum interval: {time_diffs.max()}")
else:
    print("Not enough valid timestamps to calculate intervals.")


# 6. Duplicate timestamps
duplicate_timestamp_count = int(df["obstime"].duplicated().sum())

print("\n========== DUPLICATE TIMESTAMPS ==========")
print(f"Duplicate timestamps: {duplicate_timestamp_count}")

if duplicate_timestamp_count:
    duplicate_rows = df[df["obstime"].duplicated(keep=False)]
    print(duplicate_rows.sort_values("obstime").head(20))


# 7. Identify expected weather columns
expected_columns = ["tempr", "ap", "ws", "wd", "rh"]
weather_columns = [column for column in expected_columns if column in df.columns]
missing_columns = [column for column in expected_columns if column not in df.columns]

print("\n========== WEATHER VARIABLES ==========")
print("Found:", weather_columns)
if missing_columns:
    print("Not found:", missing_columns)


# 8. Plot each weather variable over time
if weather_columns and not df.empty:
    fig, axes = plt.subplots(
        nrows=len(weather_columns),
        ncols=1,
        figsize=(15, 3.2 * len(weather_columns)),
        sharex=True,
    )

    if len(weather_columns) == 1:
        axes = [axes]

    for axis, column in zip(axes, weather_columns):
        axis.plot(df["obstime"], df[column], linewidth=0.6)
        axis.set_title(f"{column} over time")
        axis.set_ylabel(column)
        axis.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Timestamp")
    fig.suptitle("AWS Weather Variables Over Time", y=1.002)
    plt.tight_layout()
    plt.show()


# 9. Plot numerical distributions
numeric_df = df.select_dtypes(include=np.number)

if not numeric_df.empty:
    numeric_df.hist(
        figsize=(14, 10),
        bins=40,
        edgecolor="black",
    )
    plt.suptitle("Weather Variable Distributions", y=1.02)
    plt.tight_layout()
    plt.show()


# 10. Correlation heatmap
if numeric_df.shape[1] >= 2:
    plt.figure(figsize=(9, 6))
    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        square=True,
    )
    plt.title("Correlation Between Numerical Variables")
    plt.tight_layout()
    plt.show()
else:
    print("\nCorrelation heatmap skipped: fewer than two numerical columns.")


# 11. Save a compact dataset profile
profile = {
    "rows_in_original_file": int(len(raw_df)),
    "columns_in_original_file": int(raw_df.shape[1]),
    "rows_with_valid_timestamps": int(len(df)),
    "start_timestamp": str(df["obstime"].min()) if not df.empty else None,
    "end_timestamp": str(df["obstime"].max()) if not df.empty else None,
    "unparseable_timestamps": invalid_timestamp_count,
    "duplicate_timestamps": duplicate_timestamp_count,
    "median_sampling_interval": (
        str(time_diffs.median()) if not time_diffs.empty else None
    ),
    "weather_variables_found": ", ".join(weather_columns),
}

profile_df = pd.DataFrame(list(profile.items()), columns=["item", "value"])
profile_df.to_csv(PROFILE_PATH, index=False)

print("\n========== DATASET PROFILE ==========")
print(profile_df.to_string(index=False))
print(f"\nProfile saved as: {PROFILE_PATH.name}")

print("\nFile 1 completed: Data Understanding.")
print("Next: 02_data_quality.py")
