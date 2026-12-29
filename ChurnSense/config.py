"""Central configuration for ChurnSense project."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Base directory - project root
BASE_DIR = Path(__file__).resolve().parent.parent

# Data paths
DATA_RAW_PATH = BASE_DIR / "data" / "raw"
DATA_PROCESSED_PATH = BASE_DIR / "data" / "processed"

# MLflow settings
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_ARTIFACT_ROOT = os.getenv("MLFLOW_ARTIFACT_ROOT", str(BASE_DIR / "artifacts"))

# Model settings
MODEL_RANDOM_STATE = 42
MODEL_TEST_SIZE = 0.2

# API settings
APP_ENV = os.getenv("APP_ENV", "development")
DEBUG = os.getenv("DEBUG", "True").lower() == "true"
PORT = int(os.getenv("PORT", "8000"))

# Paths (use environment variables or defaults)
RAW_DATA_FILE = os.getenv("RAW_DATA_FILE", None)
PROCESSED_DATA_FILE = os.getenv("PROCESSED_DATA_FILE", None)


def get_data_path(*parts: str) -> Path:
    """Get a data path relative to the project root."""
    return BASE_DIR.joinpath(*parts)


def get_mlflow_uri() -> str:
    """Get the MLflow tracking URI."""
    return MLFLOW_TRACKING_URI