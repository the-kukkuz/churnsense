"""Central configuration for ChurnSense project."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Base directory - project root
BASE_DIR = Path(__file__).resolve().parent

# Data paths
DATA_RAW_PATH = BASE_DIR / "data" / "raw"
DATA_PROCESSED_PATH = BASE_DIR / "data" / "processed"
ARTIFACTS_PATH = BASE_DIR / "artifacts"

# Dataset schema settings
TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"
DROP_COLUMNS = (
    ID_COLUMN,
    "gender",
    "PhoneService",
    "MultipleLines",
    "TotalCharges",
)

# MLflow settings
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "ChurnSense-Churn-Prediction")
MLFLOW_REGISTERED_MODEL_NAME = os.getenv("MLFLOW_REGISTERED_MODEL_NAME", "ChurnSense-Churn-Classifier")
MLFLOW_MODEL_ALIAS = os.getenv("MLFLOW_MODEL_ALIAS", "candidate")
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    (BASE_DIR / "mlruns_store").as_uri(),
)
MLFLOW_ARTIFACT_ROOT = os.getenv("MLFLOW_ARTIFACT_ROOT", str(BASE_DIR / "mlartifacts"))

# Model & splitting settings
MODEL_RANDOM_STATE = 42
MODEL_TEST_SIZE = 0.2
MODEL_VAL_SIZE = 0.2  # Proportion of remaining train+val split used for validation
CV_N_SPLITS = 5
PRIMARY_SCORING_METRIC = "roc_auc"

# Saved artifact paths
BEST_MODEL_PATH = ARTIFACTS_PATH / "model.pkl"
BEST_ESTIMATOR_PATH = ARTIFACTS_PATH / "best_estimator.pkl"
MODEL_CONFIG_PATH = ARTIFACTS_PATH / "model_config.pkl"
HYPERPARAMS_PATH = ARTIFACTS_PATH / "selected_hyperparameters.pkl"

# API settings
APP_ENV = os.getenv("APP_ENV", "development")
DEBUG = os.getenv("DEBUG", "True").lower() == "true"
PORT = int(os.getenv("PORT", "8000"))
RISK_LOW_THRESHOLD = float(os.getenv("RISK_LOW_THRESHOLD", "0.33"))
RISK_HIGH_THRESHOLD = float(os.getenv("RISK_HIGH_THRESHOLD", "0.66"))

# Paths (use environment variables or defaults)
RAW_DATA_FILE = os.getenv("RAW_DATA_FILE", None)
PROCESSED_DATA_FILE = os.getenv("PROCESSED_DATA_FILE", None)


def get_data_path(*parts: str) -> Path:
    """Get a data path relative to the project root."""
    return BASE_DIR.joinpath(*parts)


def get_mlflow_uri() -> str:
    """Get the MLflow tracking URI."""
    return MLFLOW_TRACKING_URI