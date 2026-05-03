# Multi-stage build: training happens in the builder, runtime image is slim.

# ---- Stage 1: builder (trains and writes models/model.joblib) ----
FROM python:3.12-slim AS builder

WORKDIR /build

COPY requirements.txt /build/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY app /build/app
COPY train_model.py /build/train_model.py

RUN python train_model.py


# ---- Stage 2: runtime (ships only what we need to serve) ----
FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# App code + the trained model artifact from the builder stage.
COPY app /app/app
COPY wsgi.py /app/wsgi.py
COPY --from=builder /build/models /app/models

# Run as a non-root user.
RUN useradd --system --uid 1001 --no-create-home appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
    CMD python -c "import urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{__import__(\"os\").environ.get(\"PORT\",\"8000\")}/health', timeout=2).status == 200 else 1)"

CMD ["sh", "-c", "gunicorn -w 2 --bind 0.0.0.0:${PORT} --access-logfile - wsgi:application"]
