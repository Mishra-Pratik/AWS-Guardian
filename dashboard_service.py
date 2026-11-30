"""Cached data access and analysis payloads for the AWS Guardian API."""

from __future__ import annotations

from functools import lru_cache
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import re

from data_loader import load_aws_data
from data_quality import assess_data_quality
from rule_detector import detect_rule_anomalies
from sensor_health import calculate_sensor_health, latest_sensor_health
from fault_injection import inject_synthetic_faults

BASE_DIR = Path(__file__).resolve().parent
SENSORS = ["tempr", "ap", "ws", "wd", "rh"]
LABELS = {"tempr": "Temperature", "ap": "Atmospheric pressure", "ws": "Wind speed", "wd": "Wind direction", "rh": "Relative humidity"}
UNITS = {"tempr": "Source unit (not documented)", "ap": "Source unit (not documented)", "ws": "Source unit (not documented)", "wd": "Degrees (assumed; verify source)", "rh": "Source unit (values near 0.01 require investigation)"}
_LATEST_EVALUATION = None


class ApiInputError(ValueError):
    """Invalid user-supplied API parameter."""


def _json_records(frame: pd.DataFrame) -> list[dict]:
    if frame.empty:
        return []
    values = frame.copy()
    for column in values.columns:
        if pd.api.types.is_datetime64_any_dtype(values[column]):
            values[column] = values[column].map(lambda x: x.isoformat() if pd.notna(x) else None)
    # Normalize after converting to dictionaries. Replacing NaN with None in a
    # float Series first lets pandas coerce None straight back to NaN, which
    # Flask emits as non-standard JSON that browser JSON.parse rejects.
    records = values.to_dict(orient="records")
    for record in records:
        for column, value in record.items():
            if value is None:
                continue
            missing = pd.isna(value)
            if isinstance(missing, (bool, np.bool_)) and missing:
                record[column] = None
            elif isinstance(value, (float, np.floating)) and not np.isfinite(value):
                record[column] = None
            elif isinstance(value, np.generic):
                record[column] = value.item()
    return records


@lru_cache(maxsize=1)
def _raw() -> pd.DataFrame:
    # Preserve unparseable timestamp rows for the Data Quality section instead
    # of making the complete dashboard unavailable.
    data = load_aws_data(BASE_DIR / "iig_bharati.csv", parse_dates=False)
    data["obstime"] = pd.to_datetime(data["obstime"], errors="coerce")
    for column in SENSORS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    return data.sort_values("obstime", na_position="first").reset_index(drop=True)


@lru_cache(maxsize=8)
def _csv(filename: str) -> pd.DataFrame:
    path = BASE_DIR / filename
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def refresh_cache() -> None:
    _raw.cache_clear()
    _csv.cache_clear()
    get_sensor_health.cache_clear()


def _hybrid() -> pd.DataFrame:
    data = _csv("hybrid_anomaly_results.csv").copy()
    if not data.empty and "obstime" in data:
        data["obstime"] = pd.to_datetime(data.obstime, errors="coerce")
    return data


def _truthy(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])


def get_dashboard_data() -> dict:
    data = _raw()
    if data.empty:
        raise FileNotFoundError("dataset")
    latest = data.iloc[-1]
    hybrid = _hybrid()
    anomaly_count = None
    latest_result = {}
    if not hybrid.empty and "hybrid_anomaly" in hybrid:
        anomaly_count = int(_truthy(hybrid.hybrid_anomaly).sum())
        valid = hybrid.dropna(subset=["obstime"])
        if not valid.empty:
            latest_result = _json_records(valid.tail(1))[0]
    health = get_sensor_health()
    chart_frame = data.tail(500).copy()
    return {
        "status": "ready",
        "dataset": {"row_count": int(len(data)), "start_time": data.obstime.min().isoformat(), "end_time": data.obstime.max().isoformat()},
        "latest_readings": {**{sensor: (float(latest[sensor]) if pd.notna(latest[sensor]) else None) for sensor in SENSORS}, "obstime": latest.obstime.isoformat()},
        "chart_data": _json_records(chart_frame),
        "detectors": {"results_available": not hybrid.empty, "latest_result": latest_result, "anomaly_count": anomaly_count},
        "sensor_health": health.get("latest", []),
        "message": "Unlabelled historical readings and available saved detector results. Flags are screening indicators, not confirmed failures.",
    }


def get_dataset_summary() -> dict:
    data = _raw()
    describe = data[SENSORS].describe().T.reset_index(names="sensor")
    wd_rad = np.deg2rad(data["wd"].dropna().to_numpy(dtype=float))
    resultant = float(np.hypot(np.sin(wd_rad).mean(), np.cos(wd_rad).mean())) if len(wd_rad) else 0.0
    for row in describe.to_dict(orient="records"):
        if row["sensor"] == "wd":
            row["mean"] = None
            row["std"] = None
            row["circular_mean_degrees"] = float(np.rad2deg(np.arctan2(np.sin(wd_rad).mean(), np.cos(wd_rad).mean())) % 360) if len(wd_rad) else None
            row["circular_std_degrees"] = float(np.rad2deg(np.sqrt(max(0.0, -2 * np.log(max(resultant, 1e-12)))))) if len(wd_rad) else None
    stats = describe.to_dict(orient="records")
    distributions = {}
    for sensor in SENSORS:
        values = data[sensor].dropna().to_numpy(dtype=float)
        counts, edges = np.histogram(values, bins=30) if len(values) else ([], [])
        distributions[sensor] = [{"center": float((edges[i] + edges[i+1]) / 2), "count": int(counts[i])} for i in range(len(counts))]
    corr_data = data[["tempr", "ap", "ws", "rh"]].copy()
    corr_data["wd_sin"] = np.sin(np.deg2rad(data.wd))
    corr_data["wd_cos"] = np.cos(np.deg2rad(data.wd))
    corr_columns = list(corr_data.columns)
    return {"status": "ready", "rows": len(data), "columns": [{"name": c, "dtype": str(data[c].dtype), "description": LABELS.get(c, c), "unit_note": UNITS.get(c, "") } for c in data.columns], "statistics": _json_records(pd.DataFrame(stats)), "correlation": {"sensors": corr_columns, "values": corr_data.corr().round(4).values.tolist(), "note":"Wind direction uses sine/cosine components because direction is circular."}, "distributions": distributions, "humidity_note": "Humidity values near 0.01 occur in the source file. Units and meaning are unverified; values are shown without rescaling."}


def _filtered(data: pd.DataFrame, args) -> pd.DataFrame:
    start, end = args.get("start"), args.get("end")
    start_time = end_time = None
    for value, name in [(start, "start"), (end, "end")]:
        if value:
            try:
                text = str(value).strip()
                # Accept the ISO value sent by <input type="date"> and
                # localized day-first forms such as 31-12-2016 or 31/12/2016.
                if re.fullmatch(r"\d{2}[-/]\d{2}[-/]\d{4}", text):
                    parsed = pd.to_datetime(text.replace("/", "-"), format="%d-%m-%Y", errors="raise")
                else:
                    parsed = pd.to_datetime(text, errors="raise")
            except (ValueError, TypeError):
                raise ApiInputError(f"Invalid {name} date.")
            if name == "start":
                start_time = parsed
            else:
                end_time = parsed
    if start_time is not None and end_time is not None and start_time > end_time:
        raise ApiInputError("The start date must be on or before the end date.")
    if start:
        data = data[data.obstime >= start_time]
    if end:
        # HTML date inputs submit YYYY-MM-DD. Treat the end as inclusive for
        # that entire calendar day instead of stopping at midnight.
        end_is_date_only = isinstance(end, str) and len(end.strip()) == 10
        if end_is_date_only:
            data = data[data.obstime < end_time + pd.Timedelta(days=1)]
        else:
            data = data[data.obstime <= end_time]
    return data


def _bounded_int(value, name: str, minimum: int, maximum: int) -> int:
    try:
        result = int(value)
    except (ValueError, TypeError):
        raise ApiInputError(f"{name} must be an integer.")
    if not minimum <= result <= maximum:
        raise ApiInputError(f"{name} must be between {minimum} and {maximum}.")
    return result


def get_dataset_records(args) -> dict:
    data = _filtered(_raw(), args)
    query = str(args.get("q", "")).strip().lower()
    if query:
        mask = data.astype(str).apply(lambda col: col.str.lower().str.contains(query, regex=False)).any(axis=1)
        data = data[mask]
    try:
        page, page_size = int(args.get("page", 1)), int(args.get("page_size", 50))
    except (ValueError, TypeError):
        raise ApiInputError("page and page_size must be integers.")
    if page < 1 or not 1 <= page_size <= 200:
        raise ApiInputError("page must be positive and page_size must be between 1 and 200.")
    total = len(data)
    return {"status": "ready", "page": page, "page_size": page_size, "total": total, "records": _json_records(data.iloc[(page-1)*page_size:page*page_size])}


def get_data_quality() -> dict:
    summary, flagged = assess_data_quality(_raw())
    data = _raw()
    gaps = data.obstime.diff()
    positive = gaps[gaps > pd.Timedelta(0)]
    interval = positive.mode().iloc[0] if not positive.empty else pd.NaT
    gap_rows = pd.DataFrame()
    if pd.notna(interval):
        gap_rows = pd.DataFrame({"obstime": data.loc[gaps > interval * 1.5, "obstime"], "gap": gaps[gaps > interval * 1.5].astype(str)})
    return {"status": "ready", "summary": _json_records(summary), "flagged_count": int(len(flagged)), "flagged_records": _json_records(flagged.head(300)), "missing_by_column": [{"column": c, "count": int(data[c].isna().sum())} for c in data], "timestamp_gaps": _json_records(gap_rows.head(300)), "duplicate_timestamps": int(data.obstime.duplicated().sum())}


def get_preprocessing() -> dict:
    files = {"train": "train_data.csv", "validation": "validation_data.csv", "test": "test_data.csv"}
    counts = {key: (len(_csv(name)) if (BASE_DIR / name).is_file() else None) for key, name in files.items()}
    bundle_path = BASE_DIR / "scaler.joblib"
    scaler_stats = []
    if bundle_path.is_file():
        try:
            import joblib
            bundle = joblib.load(bundle_path)
            scaler = bundle["scaler"]
            scaler_stats = [{"feature": name, "training_mean": float(scaler.mean_[i]), "training_scale": float(scaler.scale_[i])} for i, name in enumerate(bundle["feature_columns"])]
        except (KeyError, ValueError, OSError):
            scaler_stats = []
    processed = _csv("processed_data.csv")
    sample = processed.tail(200)
    raw_columns = [c for c in SENSORS if c in sample]
    scaled_columns = [f"{c}_scaled" for c in raw_columns if f"{c}_scaled" in sample]
    return {"status": "ready", "split_rows": counts, "scaler_available": bundle_path.is_file(), "method": "Chronological split; see saved preprocessing artifacts. The source CSV is retained." if bundle_path.is_file() else "Preprocessing artifacts are unavailable.", "features": ["tempr", "ap", "ws", "rh", "wd_sin", "wd_cos", "calendar cycles"], "missing_handling": "Saved pipeline rows exclude incomplete core measurements; missing records remain visible in Data Quality.", "scaler_stats": scaler_stats, "sample": _json_records(sample[["obstime", *raw_columns, *scaled_columns]]) if not sample.empty else []}


def get_time_series(args) -> dict:
    source = _raw()
    filter_message = None
    try:
        data = _filtered(source, args)
    except ApiInputError as exc:
        if "start date must be on or before" not in str(exc).lower():
            raise
        data = source
        filter_message = "The selected date order was invalid, so the full available dataset is shown."
    if data.empty and source.obstime.notna().any():
        data = source
        filter_message = "No observations matched those dates, so the full available dataset is shown."
    sensor = args.get("sensor", "tempr")
    if sensor not in SENSORS:
        raise ApiInputError("Unknown sensor.")
    limit = _bounded_int(args.get("limit", 500), "limit", 20, 2000)
    # Compute rolling values on the complete filtered series, then sample the
    # chart across the whole requested date range. Taking only the tail made a
    # multi-year selection appear to show just its final few weeks.
    # Wind-direction statistics all use the same rows with a valid timestamp
    # and direction. Other sensors keep their existing observation handling.
    analysis_data = data.dropna(subset=["obstime", sensor]).copy() if sensor == "wd" else data
    sample = analysis_data.copy()
    if sensor == "wd":
        radians = np.deg2rad(sample.wd)
        mean_sin = np.sin(radians).rolling(24, min_periods=2).mean()
        mean_cos = np.cos(radians).rolling(24, min_periods=2).mean()
        sample["rolling_mean"] = np.rad2deg(np.arctan2(mean_sin, mean_cos)) % 360
        sample["rolling_median"] = np.nan
        sample["plot_value"] = sample.wd % 360
        sample["rolling_mean_plot"] = sample["rolling_mean"]
    else:
        sample["rolling_mean"] = sample[sensor].rolling(24, min_periods=2).mean()
        sample["rolling_median"] = sample[sensor].rolling(24, min_periods=2).median()
        sample["plot_value"] = sample[sensor]
        sample["rolling_mean_plot"] = sample["rolling_mean"]
    if len(sample) > limit:
        positions = np.linspace(0, len(sample) - 1, num=limit, dtype=int)
        sample = sample.iloc[positions].copy()
    stationarity = {}
    acf_values, pacf_values = [], []
    acf_components, pacf_components = {}, {}
    wd_rad = np.deg2rad(analysis_data["wd"].to_numpy(dtype=float) % 360) if sensor == "wd" else np.array([])
    if sensor == "wd":
        # Angular correlation is represented by the two circular components.
        # Compute every directional diagnostic from this same filtered vector.
        components = {
            "sine": pd.Series(np.sin(wd_rad), index=analysis_data.index),
            "cosine": pd.Series(np.cos(wd_rad), index=analysis_data.index),
        }
        if len(analysis_data) >= 30:
            from time_series import stationarity_tests
            from statsmodels.tsa.stattools import acf, pacf
            n_lags = min(40, len(analysis_data) // 2 - 1)
            for component_name, component_values in components.items():
                stationarity.update({
                    f"{component_name}_{key}": value
                    for key, value in stationarity_tests(component_values).items()
                })
                acf_components[component_name] = acf(component_values, nlags=n_lags, fft=True).tolist()
                pacf_components[component_name] = pacf(component_values, nlags=n_lags, method="ywm").tolist()
    else:
        values = data[sensor].dropna().tail(1200).astype(float)
        if len(values) >= 30 and values.nunique() > 1:
            from time_series import stationarity_tests
            from statsmodels.tsa.stattools import acf, pacf
            stationarity = stationarity_tests(values)
            n_lags = min(40, len(values) // 2 - 1)
            acf_values = acf(values, nlags=n_lags, fft=True).tolist()
            pacf_values = pacf(values, nlags=n_lags, method="ywm").tolist()
    data_copy = analysis_data[["obstime", sensor]].copy()
    data_copy["hour"] = data_copy.obstime.dt.hour
    data_copy["month"] = data_copy.obstime.dt.month
    if sensor == "wd":
        data_copy["wd_sin"] = np.sin(np.deg2rad(data_copy.wd))
        data_copy["wd_cos"] = np.cos(np.deg2rad(data_copy.wd))
        seasonal = {}
        for period in ("hour", "month"):
            means = data_copy.groupby(period)[["wd_sin", "wd_cos"]].mean().reset_index()
            means[sensor] = np.rad2deg(np.arctan2(means.wd_sin, means.wd_cos)) % 360
            seasonal[period] = _json_records(means[[period, sensor]])
    else:
        seasonal = {"hour": _json_records(data_copy.groupby("hour", as_index=False)[sensor].mean()),
                    "month": _json_records(data_copy.groupby("month", as_index=False)[sensor].mean())}
    stationarity = {k: (v if pd.notna(v) and np.isfinite(v) else None) if isinstance(v, (int, float, np.number)) else v for k, v in stationarity.items()}
    if sensor == "wd":
        resultant = float(np.hypot(np.sin(wd_rad).mean(), np.cos(wd_rad).mean())) if len(wd_rad) else None
        statistics = pd.DataFrame([{
            "sensor": sensor,
            "count": int(len(wd_rad)),
            "circular_mean_degrees": float(np.rad2deg(np.arctan2(np.sin(wd_rad).mean(), np.cos(wd_rad).mean())) % 360) if len(wd_rad) else None,
            "circular_std_degrees": (
                float(np.rad2deg(np.sqrt(max(0.0, -2 * np.log(max(resultant, 1e-12))))))
                if resultant is not None else None
            ),
            "minimum_degrees": float(analysis_data[sensor].min()) if len(wd_rad) else None,
            "maximum_degrees": float(analysis_data[sensor].max()) if len(wd_rad) else None,
        }])
    else:
        statistics = data[[sensor]].describe().T.reset_index(names="sensor")
    valid_times = source.obstime.dropna()
    available_range = {"start": valid_times.min().date().isoformat(), "end": valid_times.max().date().isoformat()} if not valid_times.empty else {"start": None, "end": None}
    selected_times = analysis_data.obstime.dropna()
    selected_range = {"start": selected_times.min().date().isoformat(), "end": selected_times.max().date().isoformat()} if not selected_times.empty else {"start": None, "end": None}
    return {"status": "ready", "sensor": sensor, "label": LABELS[sensor], "unit_note": UNITS[sensor], "available_range": available_range, "selected_range": selected_range, "filtered_count": int(len(analysis_data)), "filter_message": filter_message, "records": _json_records(sample[["obstime", sensor, "plot_value", "rolling_mean", "rolling_mean_plot", "rolling_median"]]), "statistics": _json_records(statistics), "stationarity": stationarity, "acf": acf_values, "pacf": pacf_values, "acf_components": acf_components, "pacf_components": pacf_components, "seasonal_profiles": seasonal}


def _anomaly_frame() -> pd.DataFrame:
    data = _hybrid()
    if data.empty:
        rule = _csv("rule_based_results.csv")
        if not rule.empty:
            data = rule.copy()
            if "rule_based_anomaly" in data:
                data["hybrid_anomaly"] = data["rule_based_anomaly"]
            elif "rule_anomaly" in data:
                data["hybrid_anomaly"] = data["rule_anomaly"]
            data["evidence_status"] = "RULES_ONLY"
    if not data.empty:
        if "obstime" in data.columns:
            raw = _raw()[["obstime", *SENSORS]]
            data = data.merge(raw, on="obstime", how="left", suffixes=("", "_raw"), validate="one_to_one")
            rule = _csv("rule_based_results.csv")
            if not rule.empty and "obstime" in rule:
                rule["obstime"] = pd.to_datetime(rule.obstime, errors="coerce")
                evidence_columns = [c for c in rule.columns if c.startswith(("flag_", "quality_")) or (c.startswith("rule_") and c not in data.columns)]
                if evidence_columns:
                    data = data.merge(rule[["obstime", *evidence_columns]], on="obstime", how="left", validate="one_to_one")
        for name in ("hybrid_anomaly", "rule_based_anomaly", "isolation_anomaly", "autoencoder_anomaly"):
            if name in data:
                data[name] = _truthy(data[name])
    return data


def get_anomalies(args, timestamp: str | None = None) -> dict:
    data = _anomaly_frame()
    detector = str(args.get("detector", "hybrid"))
    detector_columns = {"hybrid":"hybrid_anomaly", "rule":"rule_based_anomaly", "isolation":"isolation_anomaly", "autoencoder":"autoencoder_anomaly"}
    if detector not in detector_columns:
        raise ApiInputError("Unknown detector.")
    flag = detector_columns[detector]
    if data.empty or flag not in data:
        return {"status": "ready", "available": False, "records": [], "message": "Saved detector results are unavailable."}
    data = data[data[flag].fillna(False)]
    total_count = int(len(data))
    sensor_counts = None
    sensor_note = "This detector flags a multivariate observation; individual sensor attribution is not available."
    if detector == "rule":
        sensor_counts = {}
        for sensor in SENSORS:
            columns = [c for c in data.columns if c.startswith(f"rule_{sensor}_")]
            sensor_counts[sensor] = int(data[columns].fillna(False).astype(bool).any(axis=1).sum()) if columns else None
        sensor_note = "Counts include per-sensor rule evidence among rows flagged by the selected detector."
    if timestamp:
        try:
            requested = pd.to_datetime(timestamp, errors="raise")
        except (ValueError, TypeError):
            raise ApiInputError("Invalid observation timestamp.")
        data = data[data.obstime == requested]
    else:
        data = data.sort_values("obstime", ascending=False).head(_bounded_int(args.get("limit", 100), "limit", 1, 500))
    threshold = None
    if detector == "isolation":
        summary = _csv("isolation_forest_summary.csv")
        matches = summary[summary.metric.astype(str).eq("anomaly_score_threshold")] if "metric" in summary else pd.DataFrame()
        if not matches.empty:
            threshold = float(matches.iloc[0]["value"])
    elif detector == "autoencoder":
        summary = _csv("autoencoder_summary.csv")
        matches = summary[summary.metric.astype(str).eq("reconstruction_error_threshold")] if "metric" in summary else pd.DataFrame()
        if not matches.empty:
            threshold = float(matches.iloc[0]["value"])
    return {"status": "ready", "available": True, "detector": detector, "threshold": threshold, "count": total_count, "sensor_counts": sensor_counts, "sensor_note": sensor_note, "records": _json_records(data), "message": "Statistical/synthetic detector flags are not confirmed failure labels."}


def get_hybrid(args) -> dict:
    data = _anomaly_frame()
    if data.empty:
        return {"status": "ready", "available": False, "records": []}
    return {"status": "ready", "available": True, "records": _json_records(data.tail(_bounded_int(args.get("limit", 200), "limit", 1, 500)))}


@lru_cache(maxsize=1)
def get_sensor_health() -> dict:
    results = detect_rule_anomalies(_raw())
    health = calculate_sensor_health(results)
    # Sample across the complete history so long-running trends (including
    # older RH flags) are not hidden by a recent-only tail window.
    history_limit = 1500
    if len(health) > history_limit:
        positions = np.linspace(0, len(health) - 1, num=history_limit, dtype=int)
        history = health.iloc[positions]
    else:
        history = health
    return {"status": "ready", "latest": _json_records(latest_sensor_health(health)), "history": _json_records(history), "interpretation": "Heuristic trend from transparent rule flags; not a calibrated probability of failure."}


def get_model_evaluation() -> dict:
    if _LATEST_EVALUATION is not None:
        return _LATEST_EVALUATION
    metrics = _csv("model_evaluation_metrics.csv")
    predictions = _csv("model_evaluation_predictions.csv")
    comparison_preview = []
    if not predictions.empty and "synthetic_anomaly" in predictions:
        affected = np.flatnonzero(_truthy(predictions.synthetic_anomaly).to_numpy())
        indices = sorted({j for i in affected for j in range(max(0, i-24), min(len(predictions), i+25))})
        comparison_cols = [c for c in predictions.columns if c == "obstime" or c.endswith("_original") or c.endswith("_corrupted")]
        if indices and comparison_cols:
            comparison_preview = _json_records(predictions.iloc[indices][comparison_cols])
    return {"status": "ready", "available": not metrics.empty, "label": "Synthetic fault evaluation only", "metrics": _json_records(metrics), "predictions": _json_records(predictions.tail(500)), "comparison_preview": comparison_preview, "message": "No verified sensor-failure labels exist in the source dataset."}


def run_synthetic_evaluation(body: dict) -> dict:
    """Evaluate all available detectors against reproducible test-copy faults."""
    if not isinstance(body, dict):
        raise ApiInputError("Expected a JSON object.")
    fault_types = tuple(body.get("fault_types", ["spike", "drift", "frozen", "noise"]))
    if not fault_types or set(fault_types) - {"spike", "drift", "frozen", "noise"}:
        raise ApiInputError("Select one or more supported fault types.")
    try:
        fraction = float(body.get("fraction", 0.01))
        seed = int(body.get("seed", 42))
        intensity = float(body.get("intensity", 3.0))
    except (ValueError, TypeError):
        raise ApiInputError("Fault fraction, intensity, and seed must be numeric.")
    if not 0.002 <= fraction <= 0.1 or not 0.25 <= intensity <= 10 or seed < 0:
        raise ApiInputError("Use fraction 0.002–0.1, intensity 0.25–10, and a nonnegative seed.")
    test_path = BASE_DIR / "test_data.csv"
    scaler_path = BASE_DIR / "scaler.joblib"
    if not test_path.is_file() or not scaler_path.is_file():
        raise FileNotFoundError("test split or preprocessing artifact")
    import joblib
    from feature_engineering import engineer_features
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score

    clean = pd.read_csv(test_path)
    clean["obstime"] = pd.to_datetime(clean.obstime, errors="coerce")
    clean = clean.dropna(subset=["obstime"]).reset_index(drop=True)
    if len(clean) < 100:
        raise ApiInputError("Test split has too few rows for controlled evaluation.")
    bundle = joblib.load(scaler_path)
    scaler, feature_columns, scaled_columns = bundle["scaler"], bundle["feature_columns"], bundle["scaled_columns"]
    if_bundle = joblib.load(BASE_DIR / "isolation_forest.joblib") if (BASE_DIR / "isolation_forest.joblib").is_file() else None
    ae_model = None
    ae_threshold = None
    if (BASE_DIR / "autoencoder.keras").is_file():
        try:
            import joblib
            import tensorflow as tf
            ae_model = tf.keras.models.load_model(BASE_DIR / "autoencoder.keras")
            metadata_path = BASE_DIR / "autoencoder_metadata.joblib"
            if metadata_path.is_file():
                metadata = joblib.load(metadata_path)
                if metadata.get("feature_columns") != scaled_columns:
                    raise ApiInputError("Autoencoder feature schema does not match the preprocessing artifact.")
                ae_threshold = float(metadata["threshold"])
            else:
                ae_summary = _csv("autoencoder_summary.csv")
                threshold_rows = ae_summary[ae_summary.metric.astype(str).eq("reconstruction_error_threshold")] if "metric" in ae_summary else pd.DataFrame()
                if not threshold_rows.empty:
                    ae_threshold = float(threshold_rows.iloc[0]["value"])
        except ImportError:
            ae_model = None
    if if_bundle and "threshold" not in if_bundle:
        validation_path = BASE_DIR / "validation_data.csv"
        if validation_path.is_file():
            validation = pd.read_csv(validation_path)
            if_columns = if_bundle.get("scaled_columns", scaled_columns)
            if_model = if_bundle.get("model", if_bundle)
            if all(c in validation for c in if_columns):
                if_bundle["threshold"] = float(np.percentile(-if_model.score_samples(validation[if_columns]), 99.0))
    results = []
    predictions_payload = []
    ground_truth_payload = []
    comparison_payload = []
    # Small factorial sweep supplies multiple intensities and reproducible seeds.
    for intensity_factor in (0.5, 1.0, 1.5):
        for seed_offset in range(3):
            run_seed = seed + seed_offset
            run_intensity = intensity * intensity_factor
            corrupted, labels = inject_synthetic_faults(
                clean, fault_types=fault_types, fraction_per_fault=fraction,
                random_state=run_seed, intensity=run_intensity,
            )
            features = engineer_features(corrupted)
            matrix = features[feature_columns].replace([np.inf, -np.inf], np.nan)
            if matrix.isna().any().any():
                raise ApiInputError("Injected observations contain missing model features.")
            scaled = scaler.transform(matrix)
            X = pd.DataFrame(scaled, columns=scaled_columns, index=corrupted.index)
            scored = {}
            scores = {}
            rule = detect_rule_anomalies(corrupted)
            scored["Rule-based"] = rule["rule_anomaly"].astype(bool).to_numpy()
            scores["Rule-based"] = scored["Rule-based"].astype(float)
            if if_bundle:
                model = if_bundle.get("model", if_bundle)
                if_columns = if_bundle.get("scaled_columns", scaled_columns)
                X_if = X[if_columns]
                if_threshold = if_bundle.get("threshold")
                if if_threshold is not None:
                    if_scores = -model.score_samples(X_if)
                    scored["Isolation Forest"] = if_scores > float(if_threshold)
                    scores["Isolation Forest"] = if_scores
            if ae_model is not None and ae_threshold is not None:
                values = X.to_numpy(dtype=np.float32)
                reconstruction = ae_model.predict(values, verbose=0)
                errors = np.mean(np.square(values - reconstruction), axis=1)
                scored["Autoencoder"] = errors > ae_threshold
                scores["Autoencoder"] = errors
            if len(scored) >= 2:
                vote_score = np.column_stack(list(scored.values())).sum(axis=1)
                scored["Hybrid (2 of available)" ] = vote_score >= 2
                scores["Hybrid (2 of available)"] = vote_score
            truth = labels.synthetic_anomaly.to_numpy(dtype=bool)
            for name, predicted in scored.items():
                tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[False, True]).ravel()
                score = np.asarray(scores.get(name, predicted.astype(float)), dtype=float)
                auc = float(roc_auc_score(truth, score)) if len(np.unique(truth)) == 2 else None
                metric_row = {"run_seed":run_seed,"intensity":run_intensity,"fault_types":", ".join(fault_types),"model":name,"rows":len(truth),"accuracy":float(accuracy_score(truth,predicted)),"precision":float(precision_score(truth,predicted,zero_division=0)),"recall":float(recall_score(truth,predicted,zero_division=0)),"f1":float(f1_score(truth,predicted,zero_division=0)),"roc_auc":auc,"false_positive_rate":float(fp/(fp+tn)) if fp+tn else None,"false_negative_rate":float(fn/(fn+tp)) if fn+tp else None,"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}
                for fault_name in fault_types:
                    fault_mask = labels.synthetic_fault_type.eq(fault_name).to_numpy()
                    metric_row[f"{fault_name}_count"] = int(fault_mask.sum())
                    metric_row[f"{fault_name}_recall"] = float(np.asarray(predicted)[fault_mask].mean()) if fault_mask.any() else None
                results.append(metric_row)
            if intensity_factor == 1.0 and seed_offset == 0:
                output = corrupted[["obstime", *SENSORS]].copy()
                output["row_index"] = np.arange(len(output))
                output["synthetic_anomaly"] = truth
                output["synthetic_fault_type"] = labels.synthetic_fault_type.values
                output["synthetic_sensor"] = labels.synthetic_sensor.values
                for sensor in SENSORS:
                    output[f"{sensor}_original"] = clean[sensor].to_numpy()
                    output[f"{sensor}_corrupted"] = corrupted[sensor].to_numpy()
                prediction_column_names = {"Rule-based":"rule_based_prediction", "Isolation Forest":"isolation_forest_prediction", "Autoencoder":"autoencoder_prediction", "Hybrid (2 of available)":"hybrid_prediction"}
                for name, pred in scored.items():
                    output[prediction_column_names[name]] = pred
                score_column_names = {"Rule-based":"rule_anomaly_score", "Isolation Forest":"isolation_anomaly_score", "Autoencoder":"ae_reconstruction_error", "Hybrid (2 of available)":"hybrid_vote_score"}
                for name, value in scores.items():
                    output[score_column_names[name]] = value
                ground_truth_payload = _json_records(labels)
                predictions_payload = _json_records(output if body.get("_include_full_predictions") else output.head(500))
                affected = np.flatnonzero(truth)
                preview_indices = sorted({j for i in affected for j in range(max(0, i-24), min(len(output), i+25))})
                comparison_columns = ["obstime", "synthetic_anomaly", "synthetic_fault_type", "synthetic_sensor"]
                comparison_columns.extend(f"{sensor}_original" for sensor in SENSORS)
                comparison_columns.extend(f"{sensor}_corrupted" for sensor in SENSORS)
                comparison_payload = _json_records(
                    output.iloc[preview_indices][comparison_columns]
                ) if preview_indices else []
    global _LATEST_EVALUATION
    available_models = sorted({row["model"] for row in results})
    expected_models = {"Rule-based", "Isolation Forest", "Autoencoder", "Hybrid (2 of available)"}
    unavailable_models = sorted(expected_models - set(available_models))
    evaluation_note = "Available detectors were evaluated on identical injected test copies. Synthetic metrics do not establish real-world failure accuracy."
    if unavailable_models:
        evaluation_note += " Missing artifacts: " + ", ".join(unavailable_models) + "."
    _LATEST_EVALUATION = {"status":"ready","available":True,"label":"Synthetic evaluation results only","runs":9,"metrics":results,"predictions":predictions_payload,"comparison_preview":comparison_payload,"ground_truth":ground_truth_payload if body.get("_include_full_predictions") else [],"available_detectors":available_models,"unavailable_detectors":unavailable_models,"message":"No verified sensor-failure labels exist in the source dataset.","note":evaluation_note}
    return _LATEST_EVALUATION


def export_report(report_type: str) -> tuple[str, str]:
    sources = {"anomalies": ("hybrid_anomaly_results.csv", "anomaly_records.csv"), "health": (None, "sensor_health_report.csv"), "quality": ("data_quality_flagged_records.csv", "data_quality_report.csv"), "evaluation": ("model_evaluation_metrics.csv", "model_evaluation_results.csv"), "dataset": ("iig_bharati.csv", "dataset_export.csv")}
    if report_type == "analysis":
        rows = []
        dashboard = get_dashboard_data()
        rows.extend({"section":"dataset", "key":k, "value":v} for k,v in dashboard["dataset"].items())
        rows.extend({"section":"quality", "key":row["metric"], "value":row["value"]} for row in get_data_quality()["summary"])
        rows.extend({"section":"sensor_health", "key":row["sensor"], "value":f'{row["health_score"]} ({row["status"]})'} for row in get_sensor_health()["latest"])
        evaluation = get_model_evaluation()
        rows.extend({"section":"model_evaluation", "key":f'{row.get("model")} · seed {row.get("run_seed")}', "value":f'F1 {row.get("f1")} · synthetic only'} for row in evaluation.get("metrics", []))
        stream = StringIO(); pd.DataFrame(rows).to_csv(stream, index=False); return stream.getvalue(), "aws_guardian_analysis.csv"
    if report_type not in sources:
        raise ApiInputError("Unsupported report type.")
    filename, download = sources[report_type]
    if report_type == "health":
        frame = pd.DataFrame(get_sensor_health()["history"])
        if frame.empty:
            raise FileNotFoundError("health")
        stream = StringIO(); frame.to_csv(stream, index=False); return stream.getvalue(), download
    if report_type == "anomalies":
        frame = _anomaly_frame()
        if frame.empty:
            raise FileNotFoundError("anomalies")
        flag = "hybrid_anomaly" if "hybrid_anomaly" in frame else "rule_based_anomaly"
        frame = frame[_truthy(frame[flag])]
        stream = StringIO(); frame.to_csv(stream, index=False); return stream.getvalue(), download
    if report_type == "quality":
        _, flagged = assess_data_quality(_raw())
        stream = StringIO(); flagged.to_csv(stream, index=False); return stream.getvalue(), download
    if report_type == "evaluation" and _LATEST_EVALUATION is not None:
        stream = StringIO(); pd.DataFrame(_LATEST_EVALUATION["metrics"]).to_csv(stream, index=False); return stream.getvalue(), download
    path = BASE_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(filename)
    return path.read_text(encoding="utf-8-sig"), download
