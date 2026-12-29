"""Tests for ChurnSense prediction module."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.models.predict import predict_batch, predict_from_dataframe, predict_single

# Sample 3-feature training data for an isolated test model
X_train_sample = np.array([[12, 70, 1], [24, 80, 0], [36, 90, 1]], dtype=float)
y_train_sample = np.array([0, 1, 0])

SINGLE_CUSTOMER = {
    "customer_id": "C001",
    "tenure": 30.0,
    "MonthlyCharges": 95.0,
    "contract_type_encoded": 0,
}
BATCH_CUSTOMERS = [
    {
        "customer_id": "C001",
        "tenure": 30.0,
        "MonthlyCharges": 95.0,
        "contract_type_encoded": 0,
    },
    {
        "customer_id": "C002",
        "tenure": 12.0,
        "MonthlyCharges": 70.0,
        "contract_type_encoded": 1,
    },
]

DATA_FOR_DF_PREDICT = pd.DataFrame(
    {
        "tenure": [12.0, 24.0, 36.0],
        "MonthlyCharges": [70.0, 80.0, 90.0],
        "contract_type_encoded": [0, 1, 0],
    }
)


@pytest.fixture()
def sample_model_path(tmp_path):
    """Fit and persist a temporary model without overwriting production artifacts."""
    clf = RandomForestClassifier(n_estimators=10, random_state=42)
    clf.fit(X_train_sample, y_train_sample)
    path = tmp_path / "test_model.pkl"
    joblib.dump(clf, path)
    return path, clf


def test_predict_single(sample_model_path):
    """Test single prediction."""
    _, model = sample_model_path
    result = predict_single(model, SINGLE_CUSTOMER)

    assert "churn_probability" in result
    assert "churn_prediction" in result
    assert "confidence" in result
    assert 0 <= result["churn_probability"] <= 1
    assert result["churn_prediction"] in [0, 1]
    assert 0 <= result["confidence"] <= 1


def test_predict_batch(sample_model_path):
    """Test batch prediction."""
    model_path, _ = sample_model_path
    results = predict_batch(BATCH_CUSTOMERS, model_path=model_path)

    assert len(results) == len(BATCH_CUSTOMERS)
    for result in results:
        assert "customer_id" in result
        assert "churn_probability" in result
        assert "churn_prediction" in result
        assert "confidence" in result


def test_predict_from_dataframe(sample_model_path):
    """Test prediction from DataFrame."""
    model_path, _ = sample_model_path
    results_df = predict_from_dataframe(DATA_FOR_DF_PREDICT, model_path=model_path)

    assert "churn_probability" in results_df.columns
    assert "churn_prediction" in results_df.columns
    assert "confidence" in results_df.columns
    assert len(results_df) == len(DATA_FOR_DF_PREDICT)
