"""ChurnSense prediction module.

Handles model predictions and batch prediction functionality.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import BEST_MODEL_PATH, ID_COLUMN
from src.models.train import load_model

# Model path
MODEL_PATH = BEST_MODEL_PATH


def _prepare_features(model: Any, data: dict[str, Any] | pd.DataFrame) -> pd.DataFrame | np.ndarray:
    """Prepare dict or DataFrame input to match the fitted model's expected format."""
    id_keys = {"customer_id", ID_COLUMN}

    if isinstance(data, dict):
        cleaned = {k: v for k, v in data.items() if k not in id_keys}
        if hasattr(model, "feature_names_in_"):
            return pd.DataFrame([cleaned])
        return np.array([list(cleaned.values())], dtype=float)

    drop_cols = [c for c in id_keys if c in data.columns]
    cleaned_df = data.drop(columns=drop_cols) if drop_cols else data
    if hasattr(model, "feature_names_in_"):
        return cleaned_df
    return cleaned_df.to_numpy()


def predict_single(model: Any, customer_features: dict[str, Any]) -> dict[str, float | int]:
    """Make a single prediction using the trained model."""
    features = _prepare_features(model, customer_features)

    probabilities = model.predict_proba(features)[0]
    churn_probability = float(probabilities[1])
    churn_prediction = int(model.predict(features)[0])
    confidence = float(np.max(probabilities))

    return {
        "churn_probability": churn_probability,
        "churn_prediction": churn_prediction,
        "confidence": confidence,
    }


def predict_batch(
    customers: list[dict[str, Any]],
    model_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Make batch predictions using the trained model."""
    model = load_model(model_path or MODEL_PATH)

    results = []
    for customer_features in customers:
        result = predict_single(model, customer_features)
        result["customer_id"] = customer_features.get(
            "customer_id", customer_features.get(ID_COLUMN, "unknown")
        )
        results.append(result)

    return results


def predict_from_dataframe(
    df: pd.DataFrame,
    model_path: Path | None = None,
) -> pd.DataFrame:
    """Make predictions on a complete DataFrame."""
    model = load_model(model_path or MODEL_PATH)
    features = _prepare_features(model, df)

    probabilities = model.predict_proba(features)
    y_pred = model.predict(features)

    results_df = df.copy()
    results_df["churn_probability"] = probabilities[:, 1]
    results_df["churn_prediction"] = y_pred
    results_df["confidence"] = np.max(probabilities, axis=1)

    return results_df
