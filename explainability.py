"""Model explainability helpers for AWS Guardian."""

from __future__ import annotations

import numpy as np
import pandas as pd


def explain_anomaly_row(
    row: pd.Series | dict,
    feature_columns: list[str],
    reference: pd.DataFrame,
    top_n: int = 5,
) -> pd.DataFrame:
    """Rank features that differ most from a reference population.

    This is a descriptive deviation explanation, not a causal explanation.
    Prefer passing a training/reference DataFrame to avoid using test data
    statistics when explaining held-out observations.
    """
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    missing = [column for column in feature_columns if column not in reference.columns]
    if missing:
        raise ValueError(f"Reference data is missing features: {missing}")

    reference_values = reference[feature_columns].apply(
        pd.to_numeric, errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

    row_values = pd.Series(row)
    missing_row = [column for column in feature_columns if column not in row_values]
    if missing_row:
        raise ValueError(f"Observation is missing features: {missing_row}")

    means = reference_values.mean()
    standard_deviations = reference_values.std(ddof=0).replace(0, np.nan)
    values = pd.to_numeric(row_values[feature_columns], errors="coerce")

    z_scores = (values - means) / standard_deviations
    explanation = pd.DataFrame({
        "feature": feature_columns,
        "observed_value": values.values,
        "reference_mean": means.values,
        "reference_std": standard_deviations.values,
        "standardized_deviation": z_scores.values,
    })
    explanation["absolute_deviation"] = explanation[
        "standardized_deviation"
    ].abs()
    explanation = explanation.replace([np.inf, -np.inf], np.nan)
    return (
        explanation.dropna(subset=["absolute_deviation"])
        .sort_values("absolute_deviation", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def summarize_detector_evidence(row: pd.Series | dict) -> list[str]:
    """Create short evidence statements from available detector flags."""
    item = pd.Series(row)
    statements = []

    labels = [
        (("rule_anomaly", "rule_based_anomaly"), "Rule-based screening flagged this observation."),
        (("if_anomaly", "isolation_anomaly"), "Isolation Forest classified this observation as unusual."),
        (("ae_anomaly", "autoencoder_anomaly"), "The autoencoder reconstruction error exceeded its threshold."),
    ]

    for columns, message in labels:
        column = next((candidate for candidate in columns if candidate in item.index), None)
        value = item[column] if column is not None else pd.NA
        if pd.notna(value) and (str(value).strip().lower() in {"true", "1", "yes"}):
            statements.append(message)

    if not statements:
        statements.append("No available detector flagged this observation.")

    if "evidence_status" in item.index and item["evidence_status"] == "PARTIAL":
        statements.append("Detector evidence is incomplete; interpret this result cautiously.")

    return statements


if __name__ == "__main__":
    print("explainability.py is a reusable module.")
    print("Import explain_anomaly_row() or summarize_detector_evidence().")
