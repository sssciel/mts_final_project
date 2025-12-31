"""
Pydantic schemas for request/response validation.
"""
from pydantic import BaseModel, Field
from typing import Optional, List
from enum import Enum
from datetime import datetime


class GenderEnum(str, Enum):
    male = "Male"
    female = "Female"


class YesNoEnum(str, Enum):
    yes = "Yes"
    no = "No"


class ContractEnum(str, Enum):
    month_to_month = "Month-to-month"
    one_year = "One year"
    two_year = "Two year"


class InternetServiceEnum(str, Enum):
    dsl = "DSL"
    fiber_optic = "Fiber optic"
    no = "No"


class PaymentMethodEnum(str, Enum):
    electronic_check = "Electronic check"
    mailed_check = "Mailed check"
    bank_transfer = "Bank transfer (automatic)"
    credit_card = "Credit card (automatic)"


class CustomerFeatures(BaseModel):
    """Input features for churn prediction."""
    
    customer_id: str = Field(..., description="Unique customer identifier")
    gender: GenderEnum = Field(..., description="Customer gender")
    SeniorCitizen: int = Field(..., ge=0, le=1, description="Is senior citizen (0/1)")
    Partner: YesNoEnum = Field(..., description="Has partner")
    Dependents: YesNoEnum = Field(..., description="Has dependents")
    tenure: int = Field(..., ge=0, description="Months with service")
    PhoneService: YesNoEnum = Field(..., description="Has phone service")
    MultipleLines: str = Field(..., description="Multiple lines status")
    InternetService: InternetServiceEnum = Field(..., description="Internet service type")
    OnlineSecurity: str = Field(..., description="Online security status")
    OnlineBackup: str = Field(..., description="Online backup status")
    DeviceProtection: str = Field(..., description="Device protection status")
    TechSupport: str = Field(..., description="Tech support status")
    StreamingTV: str = Field(..., description="Streaming TV status")
    StreamingMovies: str = Field(..., description="Streaming movies status")
    Contract: ContractEnum = Field(..., description="Contract type")
    PaperlessBilling: YesNoEnum = Field(..., description="Paperless billing")
    PaymentMethod: PaymentMethodEnum = Field(..., description="Payment method")
    MonthlyCharges: float = Field(..., ge=0, description="Monthly charges in $")
    TotalCharges: float = Field(..., ge=0, description="Total charges in $")

    class Config:
        json_schema_extra = {
            "example": {
                "customer_id": "7590-VHVEG",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 1,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 29.85,
                "TotalCharges": 29.85
            }
        }


class PredictionResponse(BaseModel):
    """Response with churn prediction."""
    
    customer_id: str = Field(..., description="Customer identifier")
    churn_probability: float = Field(..., ge=0, le=1, description="Probability of churn")
    churn_prediction: bool = Field(..., description="Binary churn prediction")
    risk_level: str = Field(..., description="Risk level: low/medium/high")
    prediction_id: str = Field(..., description="Unique prediction ID")
    model_version: str = Field(..., description="Model version used")
    timestamp: datetime = Field(..., description="Prediction timestamp")

    class Config:
        json_schema_extra = {
            "example": {
                "customer_id": "7590-VHVEG",
                "churn_probability": 0.73,
                "churn_prediction": True,
                "risk_level": "high",
                "prediction_id": "pred_abc123",
                "model_version": "1.0.0",
                "timestamp": "2025-12-31T12:00:00"
            }
        }


class BatchPredictionRequest(BaseModel):
    """Request for batch predictions."""
    customers: List[CustomerFeatures]


class BatchPredictionResponse(BaseModel):
    """Response with batch predictions."""
    predictions: List[PredictionResponse]
    total_count: int
    high_risk_count: int
    processing_time_ms: float


class AsyncPredictionRequest(BaseModel):
    """Request for async prediction via Kafka."""
    customer: CustomerFeatures
    callback_url: Optional[str] = Field(None, description="Webhook URL for result")


class AsyncPredictionResponse(BaseModel):
    """Response confirming async prediction request."""
    request_id: str
    status: str = "queued"
    message: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    database_connected: bool
    kafka_connected: bool
    version: str


class ModelInfoResponse(BaseModel):
    """Model information response."""
    model_name: str
    model_version: str
    trained_at: datetime
    features_count: int
    roc_auc: float
    pr_auc: float
    threshold: float


class ReloadModelResponse(BaseModel):
    """Response after model reload."""
    status: str
    old_version: str
    new_version: str
    message: str
