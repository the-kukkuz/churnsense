# ChurnSense Dockerfile
# ---------------------------------------------------------
# Multi-stage build for ChurnSense churn prediction system
# ---------------------------------------------------------

# ---- Base Image ----
FROM python:3.11-slim as base

# Set working directory
WORKDIR /app

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*


# ---- Dependencies Stage ----
FROM base as dependencies

# Install Python dependencies
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt


# ---- Application Stage ----
FROM base as app

# Copy installed dependencies
COPY --from=dependencies /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages

# Copy project code
COPY src ./src
COPY notebooks ./notebooks
COPY reports ./reports
COPY artifacts ./artifacts
COPY mlruns ./mlruns

# Copy config and env
COPY .env.example .env.example
COPY config.py config.py

# Set working directory
WORKDIR /app

# Expose FastAPI port
EXPOSE 8000

# Command to run the application (supports Render dynamic $PORT)
CMD ["sh", "-c", "python -m uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]