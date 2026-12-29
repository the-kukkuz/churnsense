"""Tests for ChurnSense API module."""

import pytest
from fastapi.testclient import TestClient
from src.api.main import app

# Create test client
client = TestClient(app)


def test_root_endpoint():
    """Test root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    assert "version" in data
    print("✓ test_root_endpoint passed")


def test_health_endpoint():
    """Test health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    print("✓ test_health_endpoint passed")


def test_schemas_import():
    """Test that API schemas can be imported."""
    from src.api.schemas import CustomerFeatures, PredictionResult, BatchPredictionRequest
    
    # Test CustomerFeatures creation
    features = CustomerFeatures(
        customer_id="C001",
        tenure=30.0,
        monthly_charges=95.0,
    )
    assert features.customer_id == "C001"
    assert features.tenure == 30.0
    assert features.monthly_charges == 95.0
    print("✓ test_schemas_import passed")


def test_prediction_result_schema():
    """Test PredictionResult schema."""
    result = PredictionResult(
        customer_id="C001",
        churn_probability=0.75,
        churn_prediction=1,
        confidence=0.85,
    )
    assert result.customer_id == "C001"
    assert result.churn_probability == 0.75
    assert result.churn_prediction == 1
    assert result.confidence == 0.85
    print("✓ test_prediction_result_schema passed")


if __name__ == "__main__":
    test_root_endpoint()
    test_health_endpoint()
    test_schemas_import()
    test_prediction_result_schema()
    print("\nAll API tests passed!")