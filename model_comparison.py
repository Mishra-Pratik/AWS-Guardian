"""Compare AWS Guardian anomaly detectors on labelled evaluation data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)


def _safe_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Return ROC-AUC when both classes are present; otherwise NaN."""
    if len(np.unique(y_true)) < 2:
        return float("nan")
    try:
        return float(roc_auc_score(y_true, scores))
    except ValueError:
        return float("nan")


def compare_detectors(
    evaluation_df: pd.DataFrame,
    label_column: str = "synthetic_anomaly",
    prediction_columns: dict[str, str] | None = None,
    score_columns: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Calculate classification metrics for available detector predictions.

    The default columns match outputs from the reusable detector modules.
    Synthetic labels measure performance only on the injected fault scenarios;
    they are not evidence of accuracy on real-world sensor failures.
    """
    if label_column not in evaluation_df.columns:
        raise ValueError(f"Missing ground-truth label column: {label_column}")

    prediction_columns = prediction_columns or {
        "Rule-based": ("rule_anomaly", "rule_based_anomaly", "rule_based_prediction"),
        "Isolation Forest": ("if_anomaly", "isolation_anomaly", "isolation_forest_prediction"),
        "Autoencoder": ("ae_anomaly", "autoencoder_anomaly", "autoencoder_prediction"),
        "Evidence fusion": ("hybrid_anomaly", "hybrid_prediction"),
    }
    score_columns = score_columns or {
        "Rule-based": ("rule_score", "rule_anomaly_score"),
        "Isolation Forest": ("if_anomaly_score", "isolation_anomaly_score"),
        "Autoencoder": ("ae_reconstruction_error", "reconstruction_error"),
        "Evidence fusion": ("hybrid_vote_score",),
    }

    y_true = evaluation_df[label_column].fillna(False).astype(bool).to_numpy()
    rows = []

    for model_name, prediction_column in prediction_columns.items():
        candidates = (prediction_column,) if isinstance(prediction_column, str) else prediction_column
        prediction_column = next((column for column in candidates if column in evaluation_df), None)
        if prediction_column is None:
            continue

        valid = evaluation_df[prediction_column].notna().to_numpy()
        if not valid.any():
            continue

        actual = y_true[valid]
        values = evaluation_df.loc[valid, prediction_column]
        predicted = values.map(lambda v: str(v).strip().lower() in {"true", "1", "yes"} if isinstance(v, str) else bool(v)).to_numpy()

        tn, fp, fn, tp = confusion_matrix(
            actual, predicted, labels=[False, True]
        ).ravel()

        score_candidates = score_columns.get(model_name, ())
        score_candidates = (score_candidates,) if isinstance(score_candidates, str) else score_candidates
        score_column = next((column for column in score_candidates if column in evaluation_df), None)
        auc = float("nan")
        if score_column and score_column in evaluation_df.columns:
            scores = pd.to_numeric(
                evaluation_df.loc[valid, score_column], errors="coerce"
            ).to_numpy()
            finite = np.isfinite(scores)
            if finite.any():
                auc = _safe_auc(actual[finite], scores[finite])

        rows.append({
            "model": model_name,
            "evaluated_rows": int(valid.sum()),
            "accuracy": accuracy_score(actual, predicted),
            "precision": precision_score(actual, predicted, zero_division=0),
            "recall": recall_score(actual, predicted, zero_division=0),
            "f1_score": f1_score(actual, predicted, zero_division=0),
            "roc_auc": auc,
            "true_positive": int(tp),
            "false_positive": int(fp),
            "true_negative": int(tn),
            "false_negative": int(fn),
            "false_positive_rate": float(fp / (fp + tn)) if fp + tn else float("nan"),
            "false_negative_rate": float(fn / (fn + tp)) if fn + tp else float("nan"),
        })

    if not rows:
        raise ValueError("No usable detector prediction columns were found.")

    return pd.DataFrame(rows).sort_values(
        "f1_score", ascending=False
    ).reset_index(drop=True)


if __name__ == "__main__":
    print("model_comparison.py is a reusable module.")
    print("Import compare_detectors() and pass a DataFrame containing labels and predictions.")
