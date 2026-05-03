"""WSGI entry point for gunicorn.

Run locally:
    gunicorn -w 2 --bind 0.0.0.0:8000 wsgi:application
"""

from __future__ import annotations

from app import create_app

application = create_app()


if __name__ == "__main__":
    # `python wsgi.py` for quick local checks; use gunicorn in containers.
    application.run(host="0.0.0.0", port=8000, debug=False)
