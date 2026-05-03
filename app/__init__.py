"""Flask app factory for the ML deployment service."""

from __future__ import annotations

from flask import Flask

from app.api import bp as api_bp
from app.model import classifier


def create_app() -> Flask:
    app = Flask(__name__)
    app.register_blueprint(api_bp)

    # Load model once at boot so the first request is fast.
    classifier.load()
    return app
