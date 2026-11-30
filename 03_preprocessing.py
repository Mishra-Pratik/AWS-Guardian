"""
AWS Guardian — File 3: Data Preprocessing

Purpose:
Prepare the AWS dataset for time-series analysis and machine-learning models.

This script:
- Parses and sorts timestamps.
- Converts sensor columns to numeric values.
- Preserves the original dataset.
- Creates time-derived and circular wind-direction features.
- Separates the data chronologically into train, validation, and test sets.
- Fits the scaler on training data only to prevent data leakage.
- Saves the processed datasets and fitted scaler.

Run:
    python 03_preprocessing.py

Input:
    iig_bharati.csv

Outputs:
    processed_data.csv
    train_data.csv
    validation_data.csv
    test_data.csv
    scaler.joblib
    preprocessing_summary.csv
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "iig_bharati.csv"

TIMESTAMP_COLUMN = "obstime"
SENSOR_COLUMNS = ["tempr", "ap", "ws", "rh"]

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

# Wind direction is represented as sin/cos because it is circular.
WIND_DIRECTION_COLUMN = "wd"


# ------------------------------------------------------------
# 2. Load and validate dataset
# ------------------------------------------------------------

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Cannot find {DATA_PATH.name}. "
        "Place it in the same folder as this script."
    )

df = pd.read_csv(DATA_PATH)

required_columns = [TIMESTAMP_COLUMN] + SENSOR_COLUMNS
missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
    raise KeyError(f"Missing required columns: {missing_columns}")

original_row_count = len(df)

df[TIMESTAMP_COLUMN] = pd.to_datetime(
    df[TIMESTAMP_COLUMN],
    errors="coerce"
)

# Invalid timestamps cannot be used in chronological modelling.
df = df.dropna(subset=[TIMESTAMP_COLUMN]).copy()

# Convert sensor measurements to numeric. Invalid strings become NaN.
for column in SENSOR_COLUMNS + [WIND_DIRECTION_COLUMN]:
    if column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

df = df.sort_values(TIMESTAMP_COLUMN)
df = df.drop_duplicates(subset=[TIMESTAMP_COLUMN], keep="first")
df = df.reset_index(drop=True)

if len(df) < 20:
    raise ValueError("Too few valid observations to create chronological splits.")


# ------------------------------------------------------------
# 3. Basic missing-value handling
# ------------------------------------------------------------

# Do not interpolate or fill long gaps. For this initial baseline pipeline,
# retain rows with complete core sensor measurements. The original CSV
# remains unchanged, and removed row counts are reported.
before_missing_filter = len(df)

df = df.dropna(subset=SENSOR_COLUMNS).copy()

removed_incomplete_rows = before_missing_filter - len(df)

if len(df) < 20:
    raise ValueError(
        "Too few complete observations remain after filtering missing core "
        "sensor values. Review data quality before proceeding."
    )


# ------------------------------------------------------------
# 4. Feature engineering
# ------------------------------------------------------------

# Keep timestamp as a column for chronological analysis and exports.
# Add cyclical time features so the end and start of a cycle are close.
df["hour"] = df[TIMESTAMP_COLUMN].dt.hour
df["day_of_year"] = df[TIMESTAMP_COLUMN].dt.dayofyear
df["month"] = df[TIMESTAMP_COLUMN].dt.month

df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

df["day_of_year_sin"] = np.sin(
    2 * np.pi * (df["day_of_year"] - 1) / 365.25
)
df["day_of_year_cos"] = np.cos(
    2 * np.pi * (df["day_of_year"] - 1) / 365.25
)

feature_columns = SENSOR_COLUMNS.copy()

if WIND_DIRECTION_COLUMN in df.columns:
    # Convert direction degrees into two continuous circular components.
    radians = np.deg2rad(df[WIND_DIRECTION_COLUMN] % 360)
    df["wd_sin"] = np.sin(radians)
    df["wd_cos"] = np.cos(radians)
    feature_columns.extend(["wd_sin", "wd_cos"])

feature_columns.extend([
    "hour_sin",
    "hour_cos",
    "day_of_year_sin",
    "day_of_year_cos",
])

# Retain original wind direction for display/investigation, but do not feed
# raw degrees into the model because 359° and 1° are physically close.
processed_df = df.copy()


# ------------------------------------------------------------
# 5. Chronological train/validation/test split
# ------------------------------------------------------------

n_rows = len(processed_df)

train_end = int(n_rows * TRAIN_RATIO)
validation_end = int(n_rows * (TRAIN_RATIO + VALIDATION_RATIO))

train_df = processed_df.iloc[:train_end].copy()
validation_df = processed_df.iloc[train_end:validation_end].copy()
test_df = processed_df.iloc[validation_end:].copy()

if min(len(train_df), len(validation_df), len(test_df)) == 0:
    raise ValueError("One of the chronological data splits is empty.")

print("\n========== CHRONOLOGICAL SPLIT ==========")
print(f"Training rows:   {len(train_df):,}")
print(f"Validation rows: {len(validation_df):,}")
print(f"Test rows:       {len(test_df):,}")

for name, part in [
    ("Train", train_df),
    ("Validation", validation_df),
    ("Test", test_df),
]:
    print(
        f"{name} period: "
        f"{part[TIMESTAMP_COLUMN].min()} to {part[TIMESTAMP_COLUMN].max()}"
    )


# ------------------------------------------------------------
# 6. Scale features without data leakage
# ------------------------------------------------------------

scaler = StandardScaler()

# Fit only on training data.
train_scaled = scaler.fit_transform(train_df[feature_columns])

# Validation and test data are transformed using the training scaler.
validation_scaled = scaler.transform(validation_df[feature_columns])
test_scaled = scaler.transform(test_df[feature_columns])

# Save scaled feature columns alongside timestamps and original measurements.
scaled_columns = [f"{col}_scaled" for col in feature_columns]

for part, values in [
    (train_df, train_scaled),
    (validation_df, validation_scaled),
    (test_df, test_scaled),
]:
    for index, column in enumerate(scaled_columns):
        part[column] = values[:, index]

# Reassemble scaled splits in chronological order.
processed_scaled_df = pd.concat(
    [train_df, validation_df, test_df],
    ignore_index=True
)


# ------------------------------------------------------------
# 7. Save outputs
# ------------------------------------------------------------

processed_scaled_df.to_csv(BASE_DIR / "processed_data.csv", index=False)
train_df.to_csv(BASE_DIR / "train_data.csv", index=False)
validation_df.to_csv(BASE_DIR / "validation_data.csv", index=False)
test_df.to_csv(BASE_DIR / "test_data.csv", index=False)

joblib.dump(
    {
        "scaler": scaler,
        "feature_columns": feature_columns,
        "scaled_columns": scaled_columns,
    },
    BASE_DIR / "scaler.joblib",
)

summary = pd.DataFrame([
    ("original_rows", original_row_count),
    ("rows_after_timestamp_and_duplicate_handling", before_missing_filter),
    ("rows_removed_due_to_missing_core_sensor_values", removed_incomplete_rows),
    ("final_rows", len(processed_scaled_df)),
    ("training_rows", len(train_df)),
    ("validation_rows", len(validation_df)),
    ("test_rows", len(test_df)),
    ("feature_columns", ", ".join(feature_columns)),
    ("scaled_feature_columns", ", ".join(scaled_columns)),
], columns=["item", "value"])

summary.to_csv(BASE_DIR / "preprocessing_summary.csv", index=False)

print("\n========== PREPROCESSING SUMMARY ==========")
print(summary.to_string(index=False))

print("\nGenerated files:")
for filename in [
    "processed_data.csv",
    "train_data.csv",
    "validation_data.csv",
    "test_data.csv",
    "scaler.joblib",
    "preprocessing_summary.csv",
]:
    print(f"- {filename}")

print("\nFile 3 completed: Data Preprocessing.")
