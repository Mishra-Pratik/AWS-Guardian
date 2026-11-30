"""Reusable preprocessing pipeline for AWS Guardian."""

from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import StandardScaler

from data_loader import load_aws_data
from feature_engineering import MODEL_FEATURE_COLUMNS, engineer_features


SENSOR_COLUMNS = ["tempr", "ap", "ws", "rh"]


def prepare_dataset(
    csv_path: str = "iig_bharati.csv",
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> dict:
    """Clean modelling rows, engineer features, and split chronologically.

    The source CSV is never overwritten. The scaler is fitted on training data
    only to prevent information leakage into validation and test sets.
    """
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions must sum to less than 1.")

    data = load_aws_data(csv_path, sort_by_time=True)
    data = data.drop_duplicates(subset="obstime", keep="first").copy()

    for column in ["tempr", "ap", "ws", "wd", "rh"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    # Retain the raw wind direction in the output, but do not feed its
    # discontinuous degree representation directly into the model.
    data = data.dropna(subset=["obstime"] + SENSOR_COLUMNS + ["wd"]).copy()
    features = engineer_features(data)

    feature_columns = MODEL_FEATURE_COLUMNS.copy()
    missing_features = [column for column in feature_columns if column not in features]
    if missing_features:
        raise ValueError(f"Feature engineering omitted expected model fields: {missing_features}")

    n_rows = len(features)
    train_end = int(n_rows * train_fraction)
    validation_end = int(n_rows * (train_fraction + validation_fraction))
    if train_end < 2 or validation_end <= train_end or validation_end >= n_rows:
        raise ValueError("Not enough valid rows for the requested chronological split.")

    train = features.iloc[:train_end].copy()
    validation = features.iloc[train_end:validation_end].copy()
    test = features.iloc[validation_end:].copy()

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train[feature_columns])
    validation_scaled = scaler.transform(validation[feature_columns])
    test_scaled = scaler.transform(test[feature_columns])

    scaled_columns = [f"{column}_scaled" for column in feature_columns]
    for frame, values in [
        (train, train_scaled),
        (validation, validation_scaled),
        (test, test_scaled),
    ]:
        frame.loc[:, scaled_columns] = values

    return {
        "processed": features,
        "train": train,
        "validation": validation,
        "test": test,
        "feature_columns": feature_columns,
        "scaled_feature_columns": scaled_columns,
        "scaled_columns": scaled_columns,
        "scaler": scaler,
    }


def save_preprocessed_data(result: dict) -> None:
    """Save processed splits and scaler to the current working directory."""
    from data_loader import BASE_DIR
    result["processed"].to_csv(BASE_DIR / "processed_data.csv", index=False)
    result["train"].to_csv(BASE_DIR / "train_data.csv", index=False)
    result["validation"].to_csv(BASE_DIR / "validation_data.csv", index=False)
    result["test"].to_csv(BASE_DIR / "test_data.csv", index=False)

    import joblib
    joblib.dump(
        {
            "scaler": result["scaler"],
            "feature_columns": result["feature_columns"],
            "scaled_feature_columns": result["scaled_feature_columns"],
        },
        BASE_DIR / "preprocessing_bundle.joblib",
    )
    joblib.dump(
        {"scaler": result["scaler"], "feature_columns": result["feature_columns"],
         "scaled_columns": result["scaled_columns"]},
        BASE_DIR / "scaler.joblib",
    )


if __name__ == "__main__":
    result = prepare_dataset()
    save_preprocessed_data(result)
    print("Preprocessing completed.")
    print(f"Rows: {len(result['processed'])}")
    print(
        f"Train: {len(result['train'])}, "
        f"Validation: {len(result['validation'])}, "
        f"Test: {len(result['test'])}"
    )
    print("Saved processed_data.csv, train_data.csv, validation_data.csv,")
    print("test_data.csv, and preprocessing_bundle.joblib.")
