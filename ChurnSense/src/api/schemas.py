"""Pydantic schemas for ChurnSense API."""

from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    """Schema for customer features used in prediction."""
    
    customer_id: str = Field(..., description="Unique customer identifier")
    tenure: float = Field(..., description="Customer tenure in months")
    monthly_charges: float = Field(..., description="Monthly charges billed to customer")
    # Additional features will be added as features are engineered


class PredictionResult(BaseModel):
    """Schema for model prediction results."""
    
    customer_id: str = Field(..., description="Unique customer identifier")
    churn_probability: float = Field(..., ge=0, le=1, description="Probability of churn")
    churn_prediction: int = Field(..., ge=0, le=1, description="Churn prediction (0 or 1)")
    confidence: float = Field(..., ge=0, le=1, description="Model confidence")


class BatchPredictionRequest(BaseModel):
    """Schema for batch prediction request."""
    
    customers: list[CustomerFeatures] = Field(
        ..., 
        description="List of customer feature records for batch prediction"
    )