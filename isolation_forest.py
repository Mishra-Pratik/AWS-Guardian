"""Isolation Forest anomaly detection utilities for AWS Guardian."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


DEFAULT_FEATURES = [
    "tempr", "ap", "ws", "rh",
    "wd_sin", "wd_cos",
    "hour_sin", "hour_cos",
    "day_of_year_sin", "day_of_year_cos",
]


def _select_features(
    df: pd.DataFrame, feature_columns: list[str] | None = None
) -> list[str]:
    columns = feature_columns or [
        column for column in DEFAULT_FEATURES if column in df.columns
    ]
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing model features: {missing}")
    if not columns:
        raise ValueError("No model features were found.")
    return columns


def train_isolation_forest(
    train_df: pd.DataFrame,
    feature_columns: list[str] | None = None,
    contamination: float = 0.02,
    random_state: int = 42,
) -> tuple[IsolationForest, list[str]]:
    """Fit Isolation Forest using training data only."""
    if not 0 < contamination <= 0.5:
        raise ValueError("contamination must be in the interval (0, 0.5].")

    columns = _select_features(train_df, feature_columns)
    values = train_df[columns].replace([np.inf, -np.inf], np.nan)
    if values.isna().any().any():
        raise ValueError("Training features contain missing or infinite values.")

    model = IsolationForest(
        n_estimators=300,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(values)
    return model, columns


def score_isolation_forest(
    model: IsolationForest,
    df: pd.DataFrame,
    feature_columns: list[str],
    threshold: float | None = None,
) -> pd.DataFrame:
    """Add aligned anomaly labels and high-is-anomalous scores.

    Pass a cutoff calibrated on validation scores for production inference.
    If omitted, sklearn's training contamination cutoff is used for backwards
    compatibility and the output records that no validation cutoff was used.
    """
    columns = _select_features(df, feature_columns)
    values = df[columns].replace([np.inf, -np.inf], np.nan)
    if values.isna().any().any():
        raise ValueError("Scoring features contain missing or infinite values.")

    result = df.copy()
    result["if_anomaly_score"] = -model.score_samples(values)
    if threshold is None:
        result["if_prediction"] = model.predict(values)
        result["if_anomaly"] = result["if_prediction"] == -1
    else:
        result["if_anomaly_threshold"] = float(threshold)
        result["if_prediction"] = result["if_anomaly_score"] > float(threshold)
        result["if_anomaly"] = result["if_prediction"]
    result["isolation_anomaly_score"] = result["if_anomaly_score"]
    result["isolation_anomaly"] = result["if_anomaly"]
    return result


def calibrate_isolation_forest_threshold(
    model: IsolationForest,
    validation_df: pd.DataFrame,
    feature_columns: list[str],
    percentile: float = 99.0,
) -> float:
    """Choose a score cutoff from validation observations, never test data."""
    if not 0 < percentile < 100:
        raise ValueError("percentile must be between 0 and 100.")
    columns = _select_features(validation_df, feature_columns)
    values = validation_df[columns].replace([np.inf, -np.inf], np.nan)
    if values.isna().any().any():
        raise ValueError("Validation features contain missing or infinite values.")
    return float(np.percentile(-model.score_samples(values), percentile))


def save_isolation_forest(
    model: IsolationForest,
    feature_columns: list[str],
    path: str = "isolation_forest_model.joblib",
    threshold: float | None = None,
) -> None:
    bundle = {"model": model, "feature_columns": feature_columns}
    if threshold is not None:
        bundle["threshold"] = float(threshold)
    joblib.dump(bundle, path)


def load_isolation_forest(
    path: str = "isolation_forest_model.joblib",
) -> tuple[IsolationForest, list[str]]:
    bundle = joblib.load(path)
    return bundle["model"], bundle["feature_columns"]


if __name__ == "__main__":
    print("isolation_forest.py is a reusable module.")
    print("Use train_isolation_forest() and score_isolation_forest() from a pipeline.")
