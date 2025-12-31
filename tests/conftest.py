"""
Pytest configuration and fixtures for Churn Prediction Service tests.
"""
import pytest
import requests
import time
from typing import Generator

# Base URLs for services
ML_SERVICE_URL = "http://localhost:8000"
STREAMLIT_URL = "http://localhost:8501"
GRAFANA_URL = "http://localhost:3000"
AIRFLOW_URL = "http://localhost:8080"
PROMETHEUS_URL = "http://localhost:9090"
KAFKA_UI_URL = "http://localhost:8082"


@pytest.fixture(scope="session")
def ml_service_url() -> str:
    """ML Service base URL."""
    return ML_SERVICE_URL


@pytest.fixture(scope="session")
def wait_for_services() -> None:
    """Wait for all services to be ready."""
    services = [
        (ML_SERVICE_URL, "/health"),
        (STREAMLIT_URL, "/"),
        (GRAFANA_URL, "/"),
        (PROMETHEUS_URL, "/"),
    ]
    
    max_retries = 30
    for base_url, endpoint in services:
        for i in range(max_retries):
            try:
                response = requests.get(f"{base_url}{endpoint}", timeout=5)
                if response.status_code in [200, 302]:
                    break
            except requests.exceptions.ConnectionError:
                pass
            time.sleep(1)


@pytest.fixture
def sample_customer() -> dict:
    """Sample customer data for prediction."""
    return {
        "customer_id": "test_customer_001",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 24,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "One year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 55.0,
        "TotalCharges": 1320.0
    }


@pytest.fixture
def high_risk_customer() -> dict:
    """High risk customer data for prediction."""
    return {
        "customer_id": "high_risk_001",
        "gender": "Male",
        "SeniorCitizen": 1,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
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
        "MonthlyCharges": 95.0,
        "TotalCharges": 95.0
    }


@pytest.fixture
def low_risk_customer() -> dict:
    """Low risk customer data for prediction."""
    return {
        "customer_id": "low_risk_001",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 72,
        "PhoneService": "Yes",
        "MultipleLines": "No",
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
        "MonthlyCharges": 35.0,
        "TotalCharges": 2520.0
    }


@pytest.fixture
def batch_customers(sample_customer, high_risk_customer, low_risk_customer) -> list:
    """Batch of customers for batch prediction."""
    return [sample_customer, high_risk_customer, low_risk_customer]
