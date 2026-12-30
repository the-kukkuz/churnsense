"""ChurnSense FastAPI main application."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import (
    APP_ENV,
    BEST_MODEL_PATH,
    DEBUG,
    MODEL_CONFIG_PATH,
    RISK_HIGH_THRESHOLD,
    RISK_LOW_THRESHOLD,
)
from src.api.schemas import (
    ChurnExplanationResponse,
    ChurnPredictionResponse,
    TelcoCustomerInput,
)
from src.explainability.shap_explainer import explain_customer_prediction


def _load_artifact(path: Path) -> Any:
    """Load a joblib artifact, validating existence and non-empty readability."""
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at: {path}")
    return joblib.load(path)


def load_startup_artifacts(
    app: FastAPI,
    model_path: Path | None = None,
    config_path: Path | None = None,
) -> None:
    """Load persisted inference pipeline and optional metadata into app.state."""
    resolved_model_path = Path(os.getenv("MODEL_PATH", str(model_path or BEST_MODEL_PATH)))
    resolved_config_path = Path(
        os.getenv("MODEL_CONFIG_PATH", str(config_path or MODEL_CONFIG_PATH))
    )

    app.state.model = None
    app.state.model_config = {}
    app.state.model_loaded = False
    app.state.model_error = None
    app.state.model_path = str(resolved_model_path)

    try:
        model = _load_artifact(resolved_model_path)
        if not hasattr(model, "predict_proba"):
            raise ValueError("Loaded artifact does not implement predict_proba().")
        app.state.model = model
        app.state.model_loaded = True
    except Exception as exc:
        app.state.model_error = f"{type(exc).__name__}: {exc}"
        return

    if resolved_config_path.exists():
        try:
            loaded_cfg = _load_artifact(resolved_config_path)
            if isinstance(loaded_cfg, dict):
                app.state.model_config = loaded_cfg
        except Exception as exc:
            app.state.model_error = f"Metadata load warning ({type(exc).__name__}: {exc})"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the saved model pipeline on application startup."""
    load_startup_artifacts(app)
    yield
    app.state.model = None


app = FastAPI(
    title="ChurnSense API",
    description="Customer churn prediction and model monitoring system",
    version="0.1.0",
    debug=DEBUG,
    lifespan=lifespan,
)

cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["root"])
async def root():
    """Root endpoint returning API status."""
    return {
        "message": "ChurnSense API is running",
        "version": app.version,
        "environment": APP_ENV,
    }


@app.get("/health", tags=["health"])
async def health_check(request: Request):
    """Health check endpoint verifying model readiness."""
    model_loaded = bool(getattr(request.app.state, "model_loaded", False))
    payload = {
        "status": "healthy" if model_loaded else "unhealthy",
        "model_loaded": model_loaded,
        "environment": APP_ENV,
    }
    if not model_loaded:
        payload["error"] = getattr(request.app.state, "model_error", "Model not loaded")
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload,
        )
    return payload


@app.get("/model-info", tags=["model"])
async def model_info(request: Request):
    """Return metadata for the loaded model pipeline."""
    model = getattr(request.app.state, "model", None)
    if model is None:
        detail = getattr(request.app.state, "model_error", "Model pipeline is not available.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=detail,
        )

    cfg = getattr(request.app.state, "model_config", {}) or {}
    pipeline_steps = list(model.named_steps.keys()) if hasattr(model, "named_steps") else []
    estimator = (
        model.named_steps.get("classifier", model)
        if hasattr(model, "named_steps")
        else model
    )

    return {
        "selected_model": cfg.get("selected_model", type(estimator).__name__),
        "estimator_type": type(estimator).__name__,
        "pipeline_steps": pipeline_steps,
        "model_path": getattr(request.app.state, "model_path", None),
        "scoring_metric": cfg.get("scoring_metric"),
        "registered_model": cfg.get("registered_model"),
        "environment": APP_ENV,
    }


def classify_risk(probability: float) -> str:
    """Map churn probability to a configurable risk category."""
    if probability < RISK_LOW_THRESHOLD:
        return "Low"
    if probability < RISK_HIGH_THRESHOLD:
        return "Medium"
    return "High"


@app.post("/predict", response_model=ChurnPredictionResponse, tags=["prediction"])
async def predict(customer: TelcoCustomerInput, request: Request):
    """Predict churn class, probability, and risk tier from raw customer details."""
    model = getattr(request.app.state, "model", None)
    if model is None:
        detail = getattr(request.app.state, "model_error", "Model pipeline is not available.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=detail,
        )

    raw_features = customer.model_dump(exclude={"customerID"})
    input_df = pd.DataFrame([raw_features])

    try:
        probabilities = model.predict_proba(input_df)[0]
        churn_probability = float(probabilities[1])
        predicted_churn = int(model.predict(input_df)[0])
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid input for model prediction: {exc}",
        ) from exc

    cfg = getattr(request.app.state, "model_config", {}) or {}
    reg = cfg.get("registered_model") or {}
    model_version = str(reg.get("version", "unknown"))

    return ChurnPredictionResponse(
        customer_id=customer.customerID,
        predicted_churn=predicted_churn,
        churn_probability=churn_probability,
        risk_category=classify_risk(churn_probability),
        model_version=model_version,
    )


@app.post("/explain", response_model=ChurnExplanationResponse, tags=["explainability"])
async def explain(customer: TelcoCustomerInput, request: Request):
    """Return local SHAP explanations for an individual customer prediction."""
    model = getattr(request.app.state, "model", None)
    if model is None:
        detail = getattr(request.app.state, "model_error", "Model pipeline is not available.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=detail,
        )

    model_path = Path(getattr(request.app.state, "model_path", str(BEST_MODEL_PATH)))
    try:
        explanation = explain_customer_prediction(
            customer.model_dump(exclude={"customerID"}),
            model_path=model_path,
            top_n=5,
        )
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unable to compute SHAP explanation: {exc}",
        ) from exc

    cfg = getattr(request.app.state, "model_config", {}) or {}
    reg = cfg.get("registered_model") or {}
    model_version = str(reg.get("version", "unknown"))

    return ChurnExplanationResponse(
        customer_id=customer.customerID,
        predicted_churn=explanation["predicted_class"],
        churn_probability=explanation["churn_probability"],
        positive_contributions=explanation["top_increasing_features"],
        negative_contributions=explanation["top_decreasing_features"],
        model_version=model_version,
    )
