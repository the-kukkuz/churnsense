"""Tests for ChurnSense API module."""

from fastapi.testclient import TestClient

from src.api.main import app, load_startup_artifacts
from src.api.schemas import BatchPredictionRequest, CustomerFeatures, PredictionResult

VALID_HIGH_RISK_PAYLOAD = {
    "customerID": "API-001",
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

VALID_LOW_RISK_PAYLOAD = {
    "customerID": "API-002",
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


def test_root_endpoint():
    """Test root endpoint."""
    with TestClient(app) as client:
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "version" in data


def test_health_endpoint():
    """Test health check endpoint with loaded model."""
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True


def test_model_info_endpoint():
    """Test /model-info endpoint returns loaded pipeline metadata."""
    with TestClient(app) as client:
        response = client.get("/model-info")
        assert response.status_code == 200
        data = response.json()
        assert data["selected_model"] == "gradient_boosting"
        assert data["estimator_type"] == "GradientBoostingClassifier"
        assert data["pipeline_steps"] == ["preprocessor", "classifier"]


def test_missing_model_handling(tmp_path, monkeypatch):
    """Test /health and /model-info when model file is missing."""
    missing_path = tmp_path / "does_not_exist.pkl"
    monkeypatch.setenv("MODEL_PATH", str(missing_path))

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 503
        assert health_resp.json()["status"] == "unhealthy"
        assert health_resp.json()["model_loaded"] is False

        info_resp = client.get("/model-info")
        assert info_resp.status_code == 503

    # Restore valid state
    monkeypatch.delenv("MODEL_PATH", raising=False)
    load_startup_artifacts(app)


def test_invalid_model_handling(tmp_path, monkeypatch):
    """Test /health and /model-info when model file is corrupted/invalid."""
    bad_file = tmp_path / "corrupt.pkl"
    bad_file.write_text("not a valid joblib pickle", encoding="utf-8")
    monkeypatch.setenv("MODEL_PATH", str(bad_file))

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 503
        assert health_resp.json()["model_loaded"] is False

        info_resp = client.get("/model-info")
        assert info_resp.status_code == 503

    monkeypatch.delenv("MODEL_PATH", raising=False)
    load_startup_artifacts(app)


def test_schemas_import():
    """Test that API schemas can be imported."""
    features = CustomerFeatures(
        customer_id="C001",
        tenure=30.0,
        monthly_charges=95.0,
    )
    assert features.customer_id == "C001"
    assert features.tenure == 30.0
    assert features.monthly_charges == 95.0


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


def test_predict_endpoint_valid_customers():
    """Test POST /predict returns real pipeline predictions, risk tier, and model version."""
    with TestClient(app) as client:
        high_resp = client.post("/predict", json=VALID_HIGH_RISK_PAYLOAD)
        assert high_resp.status_code == 200
        high_data = high_resp.json()
        assert high_data["customer_id"] == "API-001"
        assert high_data["predicted_churn"] == 1
        assert high_data["risk_category"] == "High"
        assert high_data["model_version"] == "1"
        assert 0.0 <= high_data["churn_probability"] <= 1.0

        low_resp = client.post("/predict", json=VALID_LOW_RISK_PAYLOAD)
        assert low_resp.status_code == 200
        low_data = low_resp.json()
        assert low_data["customer_id"] == "API-002"
        assert low_data["predicted_churn"] == 0
        assert low_data["risk_category"] == "Low"
        assert low_data["churn_probability"] < high_data["churn_probability"]


def test_predict_endpoint_invalid_payload():
    """Test POST /predict rejects invalid ranges, categories, types, missing & extra fields with 422."""
    with TestClient(app) as client:
        # 1. Invalid numerical range & invalid category
        resp = client.post(
            "/predict",
            json={**VALID_HIGH_RISK_PAYLOAD, "tenure": -5, "Contract": "Weekly"},
        )
        assert resp.status_code == 422
        assert "detail" in resp.json()

        # 2. Missing required field
        missing_payload = {k: v for k, v in VALID_HIGH_RISK_PAYLOAD.items() if k != "MonthlyCharges"}
        resp_missing = client.post("/predict", json=missing_payload)
        assert resp_missing.status_code == 422

        # 3. Wrong data type (boolean for SeniorCitizen / tenure)
        resp_type = client.post(
            "/predict",
            json={**VALID_HIGH_RISK_PAYLOAD, "SeniorCitizen": True, "tenure": False},
        )
        assert resp_type.status_code == 422

        # 4. Extra unknown field forbidden
        resp_extra = client.post(
            "/predict",
            json={**VALID_HIGH_RISK_PAYLOAD, "unknown_field": 123},
        )
        assert resp_extra.status_code == 422

        # 5. Inconsistent service combination
        resp_inconsistent = client.post(
            "/predict",
            json={**VALID_HIGH_RISK_PAYLOAD, "InternetService": "No"},
        )
        assert resp_inconsistent.status_code == 422


def test_explain_endpoint():
    """Test POST /explain returns real SHAP positive/negative contributions and rejects bad input."""
    with TestClient(app) as client:
        resp = client.post("/explain", json=VALID_HIGH_RISK_PAYLOAD)
        assert resp.status_code == 200
        data = resp.json()
        assert data["customer_id"] == "API-001"
        assert data["predicted_churn"] == 1
        assert 0.0 <= data["churn_probability"] <= 1.0
        assert len(data["positive_contributions"]) > 0
        assert all(item["shap_value"] > 0 for item in data["positive_contributions"])
        assert all(item["shap_value"] < 0 for item in data["negative_contributions"])
        assert data["model_version"] == "1"

        bad_resp = client.post(
            "/explain",
            json={**VALID_HIGH_RISK_PAYLOAD, "tenure": -1},
        )
        assert bad_resp.status_code == 422
