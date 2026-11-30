"""Flask entry point for the AWS Guardian web dashboard."""

from __future__ import annotations

from pathlib import Path

from flask import Flask, jsonify, send_from_directory

from api_routes import api


BASE_DIR = Path(__file__).resolve().parent


def create_app() -> Flask:
    """Create and configure the AWS Guardian Flask application."""
    app = Flask(__name__)
    app.register_blueprint(api)

    @app.get("/")
    def index():
        return send_from_directory(BASE_DIR, "index.html")

    @app.get("/style.css")
    def stylesheet():
        return send_from_directory(BASE_DIR, "style.css")

    @app.get("/script.js")
    def javascript():
        return send_from_directory(BASE_DIR, "script.js")

    @app.get("/plotly.min.js")
    def plotly_javascript():
        return send_from_directory(BASE_DIR, "plotly.min.js")

    @app.errorhandler(404)
    def not_found(_error):
        return jsonify({
            "status": "error",
            "message": "The requested resource was not found.",
        }), 404

    return app


app = create_app()


if __name__ == "__main__":
    # Development server. For deployment, use a production WSGI server.
    app.run(host="127.0.0.1", port=5000, debug=False)
