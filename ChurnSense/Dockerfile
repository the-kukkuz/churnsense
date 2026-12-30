# ChurnSense FastAPI Backend Dockerfile
# Multi-stage build using Python 3.11+

# ---- Dependencies Stage ----
FROM python:3.11-slim AS dependencies

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt


# ---- Runtime Stage ----
FROM python:3.11-slim AS app

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_ENV=production \
    DEBUG=False \
    PORT=8000 \
    MODEL_PATH=/app/artifacts/model.pkl \
    MODEL_CONFIG_PATH=/app/artifacts/model_config.pkl

COPY --from=dependencies /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages

# Copy only required application files and model artefacts
COPY config.py ./config.py
COPY src ./src
COPY artifacts ./artifacts

EXPOSE 8000

CMD ["sh", "-c", "python -m uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
