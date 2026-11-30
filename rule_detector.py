"""Transparent rule-based anomaly screening for AWS Guardian."""

from __future__ import annotations

import numpy as np
import pandas as pd


def detect_rule_anomalies(
    df: pd.DataFrame,
    rolling_window: int = 24,
    robust_z_threshold: float = 3.5,
    change_thresholds: dict | None = None,
    humidity_range: tuple[float, float] | None = None,
    drift_consistency: float = 0.9,
    drift_sigma: float = 8.0,
) -> pd.DataFrame:
    """Return a copy of the input with rule flags and an overall rule score.

    Robust deviations use rolling median and MAD. Optional change thresholds
    are supplied by the caller in each sensor's native units; no arbitrary
    universal physical limits are assumed for temperature or pressure.
    """
    required = {"obstime", "tempr", "ap", "ws", "wd", "rh"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if rolling_window < 3:
        raise ValueError("rolling_window must be at least 3.")
    if robust_z_threshold <= 0:
        raise ValueError("robust_z_threshold must be positive.")
    if not 0.5 < drift_consistency <= 1 or drift_sigma <= 0:
        raise ValueError("drift thresholds must be positive (consistency above 0.5).")

    result = df.copy()
    result["obstime"] = pd.to_datetime(result["obstime"], errors="coerce")
    result = result.sort_values("obstime")

    sensors = ["tempr", "ap", "ws", "wd", "rh"]
    for column in sensors:
        result[column] = pd.to_numeric(result[column], errors="coerce")

    flags = pd.DataFrame(index=result.index)
    flags["invalid_timestamp"] = result["obstime"].isna()
    flags["negative_wind_speed"] = result["ws"] < 0
    # The source's humidity units/range are undocumented (including values
    # near 0.01), so do not apply a percentage range unless the caller verifies it.
    if humidity_range is not None:
        low, high = humidity_range
        if low >= high:
            raise ValueError("humidity_range must be an increasing pair.")
        flags["humidity_out_of_range"] = (result["rh"] < low) | (result["rh"] > high)
    flags["wind_direction_out_of_range"] = (result["wd"] < 0) | (result["wd"] > 360)
    flags["nonpositive_pressure"] = result["ap"] <= 0

    # Use angular differences for wind direction so 359° and 1° are adjacent.
    working_values = {column: result[column] for column in sensors}
    valid_direction = result["wd"].notna()
    direction_groups = (~valid_direction).cumsum()
    working_values["wd"] = result["wd"].groupby(direction_groups).transform(
        lambda values: np.rad2deg(np.unwrap(np.deg2rad(values.to_numpy(dtype=float))))
    )

    for column in sensors:
        values = working_values[column]
        rolling_median = values.rolling(
            rolling_window, min_periods=max(3, rolling_window // 3)
        ).median()
        absolute_deviation = (values - rolling_median).abs()
        rolling_mad = absolute_deviation.rolling(
            rolling_window, min_periods=max(3, rolling_window // 3)
        ).median()
        robust_scale = 1.4826 * rolling_mad.replace(0, np.nan)
        robust_score = (values - rolling_median) / robust_scale
        flags[f"{column}_robust_outlier"] = robust_score.abs() > robust_z_threshold

        change = values.diff()
        previous_change = change.shift(1)
        change_median = previous_change.rolling(rolling_window, min_periods=max(3, rolling_window // 3)).median()
        change_scale = previous_change.rolling(rolling_window, min_periods=max(3, rolling_window // 3)).std().replace(0, np.nan)
        flags[f"{column}_sudden_change"] = ((change - change_median).abs() / change_scale) > 5.0

        # Compare a recent window with a preceding baseline. This only signals
        # sustained statistical movement; it is not a sensor-failure diagnosis.
        directional_consistency = np.sign(change).rolling(rolling_window, min_periods=rolling_window).mean().abs()
        historical_change_scale = change.shift(rolling_window).rolling(rolling_window * 7, min_periods=rolling_window).std()
        cumulative_move = values - values.shift(rolling_window)
        flags[f"{column}_drift"] = (directional_consistency >= drift_consistency) & (cumulative_move.abs() > drift_sigma * historical_change_scale * np.sqrt(rolling_window))

    # Optional caller-defined sudden-change limits.
    for column, threshold in (change_thresholds or {}).items():
        if column not in sensors:
            raise ValueError(f"Unknown sensor in change_thresholds: {column}")
        if threshold <= 0:
            raise ValueError(f"Change threshold for {column} must be positive.")
        delta = result[column].diff()
        if column == "wd":
            delta = ((delta + 180) % 360) - 180
        flags[f"{column}_sudden_change"] = delta.abs() > threshold

    # A frozen run is flagged only when the same value persists for at least
    # rolling_window consecutive observations.
    for column in sensors:
        same_as_previous = result[column].eq(result[column].shift())
        run_group = (~same_as_previous).cumsum()
        run_length = same_as_previous.groupby(run_group).cumcount() + 1
        flags[f"{column}_frozen_run"] = run_length >= rolling_window

    quality_flags = pd.DataFrame(index=result.index)
    for column in sensors:
        quality_flags[f"{column}_missing"] = result[column].isna()
    intervals = result["obstime"].diff()
    positive_intervals = intervals[intervals > pd.Timedelta(0)]
    expected_interval = positive_intervals.mode().iloc[0] if not positive_intervals.empty else pd.NaT
    quality_flags["irregular_interval"] = (intervals > expected_interval * 1.5) if pd.notna(expected_interval) else False

    result = pd.concat([result, flags.add_prefix("rule_"), quality_flags.add_prefix("quality_")], axis=1)
    flag_columns = list(flags.columns)
    result["rule_flag_count"] = flags.sum(axis=1).astype(int)
    result["rule_anomaly"] = result["rule_flag_count"] > 0
    # Preserve the established numbered-script and reusable-module schemas.
    result["rule_based_anomaly"] = result["rule_anomaly"]

    def severity(count: int) -> str:
        if count >= 3:
            return "HIGH"
        if count >= 1:
            return "MEDIUM"
        return "NORMAL"

    result["rule_severity"] = result["rule_flag_count"].map(severity)
    return result


if __name__ == "__main__":
    print("rule_detector.py is a reusable module.")
    print("Import detect_rule_anomalies(df) from another project file.")
