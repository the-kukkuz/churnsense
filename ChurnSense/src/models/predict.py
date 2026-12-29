"""ChurnSense prediction module.

Handles model predictions and batch prediction functionality.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from src.models.train import load_model
from src.api.schemas import CustomerFeatures, PredictionResult

# Project base directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Model path
MODEL_PATH = BASE_DIR / "artifacts" / "model.pkl"


def predict_single(model, customer_features: dict) -> dict:
    """Make a single prediction using the trained model.
    
    Args:
        model: Trained model object
        customer_features: Dictionary of customer features
        
    Returns:
        Dictionary with prediction results
    """
    # Convert to DataFrame with correct column order
    # This assumes features are already engineered and scaled
    features_array = np.array([list(customer_features.values())])
    
    # Make prediction
    churn_probability = float(model.predict_proba(features_array)[0, 1])
    churn_prediction = int(model.predict(features_array)[0])
    
    # Calculate confidence (margin between classes)
    probabilities = model.predict_proba(features_array)[0]
    confidence = float(max(probabilities))
    
    return {
        "churn_probability": churn_probability,
        "churn_prediction": churn_prediction,
        "confidence": confidence,
    }


def predict_batch(customers: list[dict]) -> list[dict]:
    """Make batch predictions using the trained model.
    
    Args:
        customers: List of dictionaries with customer features
        
    Returns:
        List of prediction result dictionaries
    """
    # Load model
    model = load_model(MODEL_PATH)
    
    results = []
    for customer_features in customers:
        result = predict_single(model, customer_features)
        result["customer_id"] = customer_features.get("customer_id", "unknown")
        results.append(result)
    
    return results


def predict_from_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Make predictions on a complete DataFrame.
    
    Args:
        df: DataFrame with customer features (already preprocessed)
        
    Returns:
        DataFrame with prediction columns added
    """
    # Load model
    model = load_model(MODEL_PATH)
    
    # Make predictions
    y_pred = model.predict(df)
    y_pred_prob = model.predict_proba(df)[:, 1]
    
    # Create result DataFrame
    results_df = df.copy()
    results_df["churn_probability"] = y_pred_prob
    results_df["churn_prediction"] = y_pred
    results_df["confidence"] = np.max(model.predict_proba(df), axis=1)
    
    return results_df