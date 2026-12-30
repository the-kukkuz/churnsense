"""Pydantic schemas for ChurnSense API."""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

YesNo = Literal["Yes", "No"]
InternetDependent = Literal["Yes", "No", "No internet service"]
INTERNET_DEPENDENT_FIELDS = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)


class TelcoCustomerInput(BaseModel):
    """Raw customer input matching the exact feature names and types of the trained pipeline."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    customerID: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=64,
        description="Optional customer identifier",
    )
    gender: Literal["Female", "Male"]
    SeniorCitizen: StrictInt = Field(
        ...,
        ge=0,
        le=1,
        description="Whether customer is a senior citizen (0 or 1)",
    )
    Partner: YesNo
    Dependents: YesNo
    tenure: float = Field(
        ...,
        ge=0,
        allow_inf_nan=False,
        description="Number of months the customer has stayed",
    )
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetDependent
    OnlineBackup: InternetDependent
    DeviceProtection: InternetDependent
    TechSupport: InternetDependent
    StreamingTV: InternetDependent
    StreamingMovies: InternetDependent
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(
        ...,
        ge=0,
        allow_inf_nan=False,
        description="Monthly amount charged to customer",
    )
    TotalCharges: Optional[float] = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="Total amount charged to customer",
    )

    @field_validator("tenure", "MonthlyCharges", "TotalCharges", mode="before")
    @classmethod
    def reject_booleans_for_numeric_fields(cls, value):
        """Prevent Python booleans from coercing to 0.0/1.0 in numeric fields."""
        if isinstance(value, bool):
            raise ValueError("Boolean values are not allowed for numeric fields.")
        return value

    @model_validator(mode="after")
    def validate_service_consistency(self):
        """Enforce Telco dataset consistency rules for phone and internet sub-services."""
        if self.PhoneService == "No" and self.MultipleLines != "No phone service":
            raise ValueError("MultipleLines must be 'No phone service' when PhoneService is 'No'.")
        if self.PhoneService == "Yes" and self.MultipleLines == "No phone service":
            raise ValueError("MultipleLines cannot be 'No phone service' when PhoneService is 'Yes'.")

        if self.InternetService == "No":
            invalid_fields = [
                field for field in INTERNET_DEPENDENT_FIELDS if getattr(self, field) != "No internet service"
            ]
            if invalid_fields:
                raise ValueError(
                    f"Fields {invalid_fields} must be 'No internet service' when InternetService is 'No'."
                )
        else:
            invalid_fields = [
                field for field in INTERNET_DEPENDENT_FIELDS if getattr(self, field) == "No internet service"
            ]
            if invalid_fields:
                raise ValueError(
                    f"Fields {invalid_fields} cannot be 'No internet service' when InternetService is '{self.InternetService}'."
                )

        return self


class ChurnPredictionResponse(BaseModel):
    """Response schema for POST /predict."""

    customer_id: Optional[str] = Field(default=None, description="Customer identifier if provided")
    predicted_churn: int = Field(..., ge=0, le=1, description="Predicted churn class (0=No, 1=Yes)")
    churn_probability: float = Field(..., ge=0, le=1, description="Predicted probability of churn")
    risk_category: Literal["Low", "Medium", "High"] = Field(..., description="Configurable churn risk tier")
    model_version: str = Field(..., description="Registered/loaded model version")


class ShapFeatureContribution(BaseModel):
    """Individual feature SHAP contribution."""

    feature: str
    shap_value: float
    transformed_value: float


class ChurnExplanationResponse(BaseModel):
    """Response schema for POST /explain."""

    customer_id: Optional[str] = Field(default=None, description="Customer identifier if provided")
    predicted_churn: int = Field(..., ge=0, le=1, description="Predicted churn class (0=No, 1=Yes)")
    churn_probability: float = Field(..., ge=0, le=1, description="Predicted probability of churn")
    positive_contributions: list[ShapFeatureContribution] = Field(
        ...,
        description="Top features increasing churn risk",
    )
    negative_contributions: list[ShapFeatureContribution] = Field(
        ...,
        description="Top features decreasing churn risk",
    )
    model_version: str = Field(..., description="Registered/loaded model version")


class CustomerFeatures(BaseModel):
    """Legacy schema for customer features used in prediction."""

    customer_id: str = Field(..., description="Unique customer identifier")
    tenure: float = Field(..., description="Customer tenure in months")
    monthly_charges: float = Field(..., description="Monthly charges billed to customer")


class PredictionResult(BaseModel):
    """Legacy schema for model prediction results."""

    customer_id: str = Field(..., description="Unique customer identifier")
    churn_probability: float = Field(..., ge=0, le=1, description="Probability of churn")
    churn_prediction: int = Field(..., ge=0, le=1, description="Churn prediction (0 or 1)")
    confidence: float = Field(..., ge=0, le=1, description="Model confidence")


class BatchPredictionRequest(BaseModel):
    """Schema for batch prediction request."""

    customers: list[CustomerFeatures] = Field(
        ...,
        description="List of customer feature records for batch prediction",
    )
