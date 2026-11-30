"""JSON and CSV API for AWS Guardian."""

from __future__ import annotations

from flask import Blueprint, Response, jsonify, request

from dashboard_service import (
    ApiInputError,
    get_anomalies,
    get_dashboard_data,
    get_dataset_records,
    get_dataset_summary,
    get_data_quality,
    get_hybrid,
    get_model_evaluation,
    get_preprocessing,
    get_sensor_health,
    get_time_series,
    export_report,
    run_synthetic_evaluation,
)

api = Blueprint("api", __name__, url_prefix="/api")


@api.get("/health")
def health_check():
    return jsonify({"status": "ok", "application": "AWS Guardian"})


def _respond(function):
    try:
        return jsonify(function())
    except FileNotFoundError:
        return jsonify({"status": "error", "message": "Required project data is unavailable."}), 404
    except ApiInputError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400
    except Exception:
        return jsonify({"status": "error", "message": "Unable to prepare this response."}), 500


@api.get("/dashboard")
def dashboard():
    return _respond(get_dashboard_data)


@api.get("/dataset/summary")
def dataset_summary():
    return _respond(get_dataset_summary)


@api.get("/dataset/records")
def dataset_records():
    return _respond(lambda: get_dataset_records(request.args))


@api.get("/data-quality")
def data_quality():
    return _respond(get_data_quality)


@api.get("/preprocessing")
def preprocessing():
    return _respond(get_preprocessing)


@api.get("/time-series")
def time_series():
    return _respond(lambda: get_time_series(request.args))


@api.get("/anomalies")
def anomalies():
    return _respond(lambda: get_anomalies(request.args))


@api.get("/anomalies/<path:timestamp>")
def anomaly_detail(timestamp):
    return _respond(lambda: get_anomalies(request.args, timestamp=timestamp))


@api.get("/hybrid")
def hybrid():
    return _respond(lambda: get_hybrid(request.args))


@api.get("/sensor-health")
def sensor_health():
    return _respond(get_sensor_health)


@api.get("/model-evaluation")
def model_evaluation():
    return _respond(get_model_evaluation)


@api.post("/model-evaluation/run")
def run_evaluation():
    body = request.get_json(silent=True) or {}
    return _respond(lambda: run_synthetic_evaluation(body))


@api.get("/reports/export/<report_type>")
def report_export(report_type):
    try:
        content, filename = export_report(report_type)
        return Response(content, mimetype="text/csv", headers={
            "Content-Disposition": f'attachment; filename="{filename}"'
        })
    except ApiInputError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400
    except FileNotFoundError:
        return jsonify({"status": "error", "message": "Required report data is unavailable."}), 404
    except Exception:
        return jsonify({"status": "error", "message": "Unable to export this report."}), 500
