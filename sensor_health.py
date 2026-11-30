"""Sensor-level health scoring utilities for AWS Guardian."""

from __future__ import annotations

import pandas as pd


SENSOR_FLAG_PREFIXES = {
    "tempr": ("tempr_robust_outlier", "tempr_frozen_run", "tempr_sudden_change", "tempr_drift", "quality_tempr_missing", "quality_irregular_interval"),
    "ap": ("ap_robust_outlier", "ap_frozen_run", "ap_sudden_change", "ap_drift", "nonpositive_pressure", "quality_ap_missing", "quality_irregular_interval"),
    "ws": ("ws_robust_outlier", "ws_frozen_run", "ws_sudden_change", "ws_drift", "negative_wind_speed", "quality_ws_missing", "quality_irregular_interval"),
    "wd": ("wd_robust_outlier", "wd_frozen_run", "wd_sudden_change", "wd_drift", "wind_direction_out_of_range", "quality_wd_missing", "quality_irregular_interval"),
    "rh": ("rh_robust_outlier", "rh_frozen_run", "rh_sudden_change", "rh_drift", "quality_rh_missing", "quality_irregular_interval"),
}


def calculate_sensor_health(
    results: pd.DataFrame,
    window: int = 24,
) -> pd.DataFrame:
    """Calculate rolling sensor-health indicators from rule-detector results.

    Health scores are heuristic monitoring indicators, not calibrated
    probabilities of sensor failure. The input should contain the output of
    rule_detector.detect_rule_anomalies().
    """
    if window < 1:
        raise ValueError("window must be at least 1.")
    if "obstime" not in results.columns:
        raise ValueError("Input must contain 'obstime'.")

    data = results.copy()
    data["obstime"] = pd.to_datetime(data["obstime"], errors="coerce")
    data = data.sort_values("obstime").reset_index(drop=True)

    output = pd.DataFrame({"obstime": data["obstime"]})

    for sensor, candidate_flags in SENSOR_FLAG_PREFIXES.items():
        available_flags = [
            f"rule_{name}" if f"rule_{name}" in data.columns else name
            for name in candidate_flags
            if f"rule_{name}" in data.columns or name in data.columns
        ]

        if not available_flags:
            output[f"{sensor}_health_score"] = 100.0
            output[f"{sensor}_health_status"] = "INSUFFICIENT_EVIDENCE"
            output[f"{sensor}_issue_count"] = 0
            continue

        flags = data[available_flags].fillna(False).astype(bool)
        issue = flags.any(axis=1)
        issue_rate = issue.astype(float).rolling(
            window=window, min_periods=1
        ).mean()

        # A transparent heuristic: 100 means no recent flags; more frequent
        # flags reduce the score. This is not a failure probability.
        score = (100.0 * (1.0 - issue_rate)).clip(0, 100)
        output[f"{sensor}_health_score"] = score.round(2)
        output[f"{sensor}_issue_count"] = flags.sum(axis=1).astype(int)
        def rolling_count(token: str) -> pd.Series:
            selected = [column for column in available_flags if token in column]
            if not selected:
                return pd.Series(0, index=data.index, dtype=int)
            return flags[selected].any(axis=1).astype(int).rolling(window=window, min_periods=1).sum().astype(int)

        frozen_count = rolling_count("frozen_run")
        drift_count = rolling_count("_drift")
        sudden_count = rolling_count("sudden_change")
        missing_count = rolling_count(f"{sensor}_missing")
        interval_count = rolling_count("quality_irregular_interval")
        persistent_count = issue.astype(int).rolling(window=window, min_periods=1).sum().astype(int)
        output[f"{sensor}_frozen_warning"] = frozen_count > 0
        output[f"{sensor}_frozen_count"] = frozen_count
        output[f"{sensor}_drift_indicator"] = drift_count > 0
        output[f"{sensor}_drift_count"] = drift_count
        output[f"{sensor}_sudden_change_count"] = sudden_count
        output[f"{sensor}_missing_count"] = missing_count
        output[f"{sensor}_irregular_interval_count"] = interval_count
        output[f"{sensor}_persistent_flag_count"] = persistent_count
        output[f"{sensor}_persistent_warning"] = persistent_count >= max(3, window // 4)

        output[f"{sensor}_health_status"] = pd.cut(
            score,
            bins=[-0.001, 60, 85, 100.001],
            labels=["POOR", "WARNING", "HEALTHY"],
        ).astype("object")

    return output


def latest_sensor_health(health_data: pd.DataFrame) -> pd.DataFrame:
    """Return the latest health score and status for each sensor."""
    if health_data.empty:
        return pd.DataFrame(columns=["sensor", "health_score", "status", "issue_count"])

    row = health_data.iloc[-1]
    records = []
    for sensor in SENSOR_FLAG_PREFIXES:
        score_column = f"{sensor}_health_score"
        if score_column not in health_data.columns:
            continue
        records.append({
            "sensor": sensor,
            "health_score": row.get(score_column),
            "status": row.get(f"{sensor}_health_status", "INSUFFICIENT_EVIDENCE"),
            "issue_count": row.get(f"{sensor}_issue_count", 0),
            "frozen_warning": row.get(f"{sensor}_frozen_warning", False),
            "frozen_count": row.get(f"{sensor}_frozen_count", 0),
            "drift_indicator": row.get(f"{sensor}_drift_indicator", False),
            "drift_count": row.get(f"{sensor}_drift_count", 0),
            "sudden_change_count": row.get(f"{sensor}_sudden_change_count", 0),
            "missing_count": row.get(f"{sensor}_missing_count", 0),
            "irregular_interval_count": row.get(f"{sensor}_irregular_interval_count", 0),
            "persistent_flag_count": row.get(f"{sensor}_persistent_flag_count", 0),
            "persistent_warning": row.get(f"{sensor}_persistent_warning", False),
        })
    return pd.DataFrame(records)


if __name__ == "__main__":
    print("sensor_health.py is a reusable module.")
    print("Import calculate_sensor_health() after running the rule detector.")
