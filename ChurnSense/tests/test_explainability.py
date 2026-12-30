"""Tests for ChurnSense SHAP local and global explainability."""

import joblib
import pytest

from config import BEST_MODEL_PATH
from src.explainability.shap_explainer import (
    explain_customer_prediction,
    explain_customer_predictions,
)

HIGH_RISK_CUSTOMER = {
    "customerID": "TEST-HIGH-001",
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.5,
    "TotalCharges": 95.5,
}

LOW_RISK_CUSTOMER = {
    "customerID": "TEST-LOW-002",
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "Yes",
    "tenure": 65,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Two year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Bank transfer (automatic)",
    "MonthlyCharges": 60.0,
    "TotalCharges": 3900.0,
}


@pytest.mark.skipif(not BEST_MODEL_PATH.exists(), reason="Trained model artifact not found")
def test_explain_single_customer_prediction():
    """Verify local SHAP explanation fields, types, and transformed feature alignment."""
    pipeline = joblib.load(BEST_MODEL_PATH)
    expected_features = set(pipeline.named_steps["preprocessor"].get_feature_names_out().tolist())

    explanation = explain_customer_prediction(HIGH_RISK_CUSTOMER, top_n=5)

    assert 0.0 <= explanation["churn_probability"] <= 1.0
    assert explanation["predicted_class"] in (0, 1)
    assert set(explanation["shap_contributions"].keys()) == expected_features
    assert len(explanation["top_increasing_features"]) <= 5
    assert len(explanation["top_decreasing_features"]) <= 5
    assert all(item["shap_value"] > 0 for item in explanation["top_increasing_features"])
    assert all(item["shap_value"] < 0 for item in explanation["top_decreasing_features"])


@pytest.mark.skipif(not BEST_MODEL_PATH.exists(), reason="Trained model artifact not found")
def test_explain_multiple_customers():
    """Verify explanations across multiple customer profiles."""
    explanations = explain_customer_predictions([HIGH_RISK_CUSTOMER, LOW_RISK_CUSTOMER], top_n=3)

    assert len(explanations) == 2
    high_risk, low_risk = explanations

    assert high_risk["churn_probability"] > low_risk["churn_probability"]
    assert high_risk["predicted_class"] == 1
    assert low_risk["predicted_class"] == 0
    assert len(high_risk["top_increasing_features"]) > 0
    assert len(low_risk["top_decreasing_features"]) > 0
