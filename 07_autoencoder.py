"""
AWS Guardian — File 7: Autoencoder Anomaly Detection

Purpose:
Train a basic dense Autoencoder to learn common patterns in the AWS sensor
measurements. Observations with unusually high reconstruction error are
flagged for investigation.

Training baseline:
The model is trained using the chronological training split. Since the
dataset has no verified normal/anomaly labels, the training split is treated
as a provisional normal-looking baseline. This assumption must be reviewed.

Threshold:
The reconstruction-error threshold is selected from the validation errors
using a configurable percentile. The held-out test split is not used to
select the threshold.

Run:
    python 07_autoencoder.py

Required inputs:
    train_data.csv
    validation_data.csv
    test_data.csv
    scaler.joblib

Generated outputs:
    autoencoder.keras
    autoencoder_results.csv
    autoencoder_summary.csv
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from autoencoder import reconstruction_errors, select_validation_threshold, train_autoencoder


# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

TRAIN_PATH = BASE_DIR / "train_data.csv"
VALIDATION_PATH = BASE_DIR / "validation_data.csv"
TEST_PATH = BASE_DIR / "test_data.csv"
SCALER_PATH = BASE_DIR / "scaler.joblib"

MODEL_PATH = BASE_DIR / "autoencoder.keras"
RESULTS_PATH = BASE_DIR / "autoencoder_results.csv"
SUMMARY_PATH = BASE_DIR / "autoencoder_summary.csv"

RANDOM_SEED = 42
EPOCHS = 60
BATCH_SIZE = 128
VALIDATION_PERCENTILE = 99.0
PATIENCE = 8


# ------------------------------------------------------------
# 2. Reproducibility and input checks
# ------------------------------------------------------------

np.random.seed(RANDOM_SEED)

for path in [TRAIN_PATH, VALIDATION_PATH, TEST_PATH, SCALER_PATH]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path.name}. "
            "Run 03_preprocessing.py first."
        )

scaler_bundle = joblib.load(SCALER_PATH)
feature_columns = scaler_bundle["feature_columns"]
scaled_columns = scaler_bundle["scaled_columns"]

train_df = pd.read_csv(TRAIN_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)
test_df = pd.read_csv(TEST_PATH)

for split_name, part in [
    ("training", train_df),
    ("validation", validation_df),
    ("test", test_df),
]:
    missing = [column for column in scaled_columns if column not in part.columns]
    if missing:
        raise KeyError(f"{split_name} data is missing features: {missing}")

    values = part[scaled_columns].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(
            f"{split_name} data contains missing or infinite scaled features."
        )

X_train = train_df[scaled_columns].to_numpy(dtype=np.float32)
X_validation = validation_df[scaled_columns].to_numpy(dtype=np.float32)
X_test = test_df[scaled_columns].to_numpy(dtype=np.float32)

if len(X_train) < 20 or len(X_validation) < 10 or len(X_test) < 10:
    raise ValueError("Not enough observations in one or more data splits.")

input_dimension = X_train.shape[1]

print("\n========== AUTOENCODER ==========")
print(f"Training observations:   {len(X_train):,}")
print(f"Validation observations: {len(X_validation):,}")
print(f"Test observations:       {len(X_test):,}")
print(f"Input features: {input_dimension}")


# ------------------------------------------------------------
# 3. Build and train the Autoencoder
# ------------------------------------------------------------
autoencoder, history = train_autoencoder(
    X_train, X_validation, epochs=EPOCHS, batch_size=BATCH_SIZE,
    patience=PATIENCE, random_seed=RANDOM_SEED,
)
autoencoder.summary()


# ------------------------------------------------------------
# 5. Calculate reconstruction errors
# ------------------------------------------------------------

train_errors, train_feature_errors = reconstruction_errors(
    autoencoder, X_train
)
validation_errors, validation_feature_errors = reconstruction_errors(
    autoencoder, X_validation
)
test_errors, test_feature_errors = reconstruction_errors(
    autoencoder, X_test
)


# ------------------------------------------------------------
# 6. Select threshold using validation data only
# ------------------------------------------------------------

threshold = select_validation_threshold(validation_errors, VALIDATION_PERCENTILE)

print("\n========== RECONSTRUCTION THRESHOLD ==========")
print(f"Validation percentile: {VALIDATION_PERCENTILE}")
print(f"Reconstruction-error threshold: {threshold:.8f}")


# ------------------------------------------------------------
# 7. Prepare results for all chronological splits
# ------------------------------------------------------------

def make_result_frame(
    source_df,
    errors,
    feature_errors,
    split_name,
):
    output = source_df.copy()
    output["reconstruction_error"] = errors
    output["autoencoder_anomaly"] = errors > threshold
    output["data_split"] = split_name

    # Store per-feature squared reconstruction errors. These indicate which
    # inputs contributed most to the reconstruction error, not causal proof.
    for index, feature in enumerate(feature_columns):
        output[f"{feature}_reconstruction_error"] = feature_errors[:, index]

    return output


train_results = make_result_frame(
    train_df, train_errors, train_feature_errors, "train"
)
validation_results = make_result_frame(
    validation_df,
    validation_errors,
    validation_feature_errors,
    "validation",
)
test_results = make_result_frame(
    test_df, test_errors, test_feature_errors, "test"
)

results = pd.concat(
    [train_results, validation_results, test_results],
    ignore_index=True,
)


# ------------------------------------------------------------
# 8. Save model and results
# ------------------------------------------------------------

autoencoder.save(MODEL_PATH)
joblib.dump({"threshold": threshold, "validation_percentile": VALIDATION_PERCENTILE,
             "feature_columns": scaled_columns, "random_seed": RANDOM_SEED},
            BASE_DIR / "autoencoder_metadata.joblib")
results.to_csv(RESULTS_PATH, index=False)

summary_rows = [
    ("validation_threshold_percentile", VALIDATION_PERCENTILE),
    ("reconstruction_error_threshold", threshold),
    ("best_training_epoch", int(np.argmin(history.history["val_loss"]) + 1)),
]

for split_name, errors in [
    ("train", train_errors),
    ("validation", validation_errors),
    ("test", test_errors),
]:
    predictions = errors > threshold
    summary_rows.extend([
        (f"{split_name}_mean_reconstruction_error", float(np.mean(errors))),
        (f"{split_name}_median_reconstruction_error", float(np.median(errors))),
        (f"{split_name}_anomaly_count", int(predictions.sum())),
        (
            f"{split_name}_anomaly_percentage",
            float(predictions.mean() * 100),
        ),
    ])

summary_df = pd.DataFrame(summary_rows, columns=["metric", "value"])
summary_df.to_csv(SUMMARY_PATH, index=False)


# ------------------------------------------------------------
# 9. Plot training history and reconstruction errors
# ------------------------------------------------------------

import matplotlib.pyplot as plt

plt.figure(figsize=(9, 4))
plt.plot(history.history["loss"], label="Training loss")
plt.plot(history.history["val_loss"], label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("MSE loss")
plt.title("Autoencoder Training History")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 4))
plt.hist(validation_errors, bins=50, alpha=0.7, label="Validation")
plt.hist(test_errors, bins=50, alpha=0.5, label="Test")
plt.axvline(
    threshold,
    linestyle="--",
    label=f"Threshold ({VALIDATION_PERCENTILE}th percentile)",
)
plt.xlabel("Reconstruction error")
plt.ylabel("Number of observations")
plt.title("Autoencoder Reconstruction Error")
plt.legend()
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 10. Print summary
# ------------------------------------------------------------

print("\n========== AUTOENCODER SUMMARY ==========")
print(summary_df.to_string(index=False))

print("\nGenerated files:")
print(f"- {MODEL_PATH.name}")
print("- autoencoder_metadata.joblib")
print(f"- {RESULTS_PATH.name}")
print(f"- {SUMMARY_PATH.name}")

print(
    "\nFile 7 completed. A high reconstruction error indicates an unusual "
    "pattern relative to the training baseline; it does not confirm sensor failure."
)
