"""Tests for ChurnSense prediction module."""

import numpy as np
import pandas as pd
from pathlib import Path
from src.models.predict import predict_single, predict_batch, predict_from_dataframe
from src.models.train import train_random_forest

# Create and train a simple model for testing
X_train_sample = np.array([[12, 70, 1], [24, 80, 0], [36, 90, 1]], dtype=float)
y_train_sample = np.array([0, 1, 0])

model = train_random_forest(X_train_sample, y_train_sample, n_estimators=10, random_state=42)

# Test data
SINGLE_CUSTOMER = {"customer_id": "C001", "tenure": 30.0, "monthly_charges": 95.0}
BATCH_CUSTOMERS = [
    {"customer_id": "C001", "tenure": 30.0, "monthly_charges": 95.0},
    {"customer_id": "C002", "tenure": 12.0, "monthly_charges": 70.0},
]

DATA_FOR_DF_PREDICT = pd.DataFrame({
    "tenure": [12.0, 24.0, 36.0],
    "monthly_charges": [70.0, 80.0, 90.0],
    "contract_type_encoded": [0, 1, 0],
})


def test_predict_single():
    """Test single prediction."""
    result = predict_single(model, SINGLE_CUSTOMER)
    
    assert "churn_probability" in result, "Missing churn_probability in result"
    assert "churn_prediction" in result, "Missing churn_prediction in result"
    assert "confidence" in result, "Missing confidence in result"
    assert 0 <= result["churn_probability"] <= 1, "Probability out of range"
    assert result["churn_prediction"] in [0, 1], "Invalid prediction"
    assert 0 <= result["confidence"] <= 1, "Confidence out of range"
    print("✓ test_predict_single passed")


def test_predict_batch():
    """Test batch prediction."""
    results = predict_batch(BATCH_CUSTOMERS)
    
    assert len(results) == len(BATCH_CUSTOMERS), "Batch size mismatch"
    for result in results:
        assert "customer_id" in result, "Missing customer_id in result"
        assert "churn_probability" in result, "Missing churn_probability in result"
        assert "churn_prediction" in result, "Missing churn_prediction in result"
        assert "confidence" in result, "Missing confidence in result"
    print("✓ test_predict_batch passed")


def test_predict_from_dataframe():
    """Test prediction from DataFrame."""
    results_df = predict_from_dataframe(DATA_FOR_DF_PREDICT)
    
    assert "churn_probability" in results_df.columns, "Missing churn_probability column"
    assert "churn_prediction" in results_df.columns, "Missing churn_prediction column"
    assert "confidence" in results_df.columns, "Missing confidence column"
    assert len(results_df) == len(DATA_FOR_DF_PREDICT), "DataFrame row mismatch"
    print("✓ test_predict_from_dataframe passed")


if __name__ == "__main__":
    test_predict_single()
    test_predict_batch()
    test_predict_from_dataframe()
    print("\nAll prediction tests passed!")