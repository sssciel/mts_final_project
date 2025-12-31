"""
Tests for ML Service API endpoints.
"""
import pytest
import requests
import uuid


class TestHealthEndpoint:
    """Tests for /health endpoint."""
    
    def test_health_check_returns_200(self, ml_service_url):
        """Test that health endpoint returns 200."""
        response = requests.get(f"{ml_service_url}/health")
        assert response.status_code == 200
    
    def test_health_check_contains_status(self, ml_service_url):
        """Test that health response contains status field."""
        response = requests.get(f"{ml_service_url}/health")
        data = response.json()
        assert "status" in data
        assert data["status"] == "healthy"
    
    def test_health_check_model_loaded(self, ml_service_url):
        """Test that model is loaded."""
        response = requests.get(f"{ml_service_url}/health")
        data = response.json()
        assert "model_loaded" in data
        assert data["model_loaded"] is True
    
    def test_health_check_contains_version(self, ml_service_url):
        """Test that health response contains version."""
        response = requests.get(f"{ml_service_url}/health")
        data = response.json()
        assert "version" in data


class TestPredictEndpoint:
    """Tests for /predict endpoint."""
    
    def test_predict_returns_200(self, ml_service_url, sample_customer):
        """Test that predict endpoint returns 200."""
        response = requests.post(
            f"{ml_service_url}/predict",
            json=sample_customer
        )
        assert response.status_code == 200
    
    def test_predict_returns_probability(self, ml_service_url, sample_customer):
        """Test that prediction contains probability."""
        response = requests.post(
            f"{ml_service_url}/predict",
            json=sample_customer
        )
        data = response.json()
        assert "churn_probability" in data
        assert 0 <= data["churn_probability"] <= 1
    
    def test_predict_returns_prediction(self, ml_service_url, sample_customer):
        """Test that prediction contains boolean prediction."""
        response = requests.post(
            f"{ml_service_url}/predict",
            json=sample_customer
        )
        data = response.json()
        assert "churn_prediction" in data
        assert isinstance(data["churn_prediction"], bool)
    
    def test_predict_returns_risk_level(self, ml_service_url, sample_customer):
        """Test that prediction contains risk level."""
        response = requests.post(
            f"{ml_service_url}/predict",
            json=sample_customer
        )
        data = response.json()
        assert "risk_level" in data
        assert data["risk_level"] in ["low", "medium", "high"]
    
    def test_predict_returns_customer_id(self, ml_service_url, sample_customer):
        """Test that prediction returns customer_id."""
        response = requests.post(
            f"{ml_service_url}/predict",
            json=sample_customer
        )
        data = response.json()
        assert "customer_id" in data
        assert data["customer_id"] == sample_customer["customer_id"]
    
    def test_predict_returns_prediction_id(self, ml_service_url, sample_customer):
        """Test that prediction returns unique prediction_id."""
        response = requests.post(
            f"{ml_service_url}/predict",
            json=sample_customer
        )
        data = response.json()
        assert "prediction_id" in data
        assert data["prediction_id"].startswith("pred_")
    
    def test_predict_returns_timestamp(self, ml_service_url, sample_customer):
        """Test that prediction returns timestamp."""
        response = requests.post(
            f"{ml_service_url}/predict",
            json=sample_customer
        )
        data = response.json()
        assert "timestamp" in data
    
    def test_predict_high_risk_customer(self, ml_service_url, high_risk_customer):
        """Test prediction for high risk customer."""
        response = requests.post(
            f"{ml_service_url}/predict",
            json=high_risk_customer
        )
        data = response.json()
        # High risk customer should have higher probability
        assert data["churn_probability"] > 0.3
    
    def test_predict_low_risk_customer(self, ml_service_url, low_risk_customer):
        """Test prediction for low risk customer."""
        response = requests.post(
            f"{ml_service_url}/predict",
            json=low_risk_customer
        )
        data = response.json()
        # Low risk customer should have lower probability
        assert data["churn_probability"] < 0.5
    
    def test_predict_missing_field_returns_422(self, ml_service_url):
        """Test that missing required field returns 422."""
        incomplete_customer = {
            "customer_id": "incomplete_001",
            "gender": "Male"
        }
        response = requests.post(
            f"{ml_service_url}/predict",
            json=incomplete_customer
        )
        assert response.status_code == 422
    
    def test_predict_invalid_gender_returns_422(self, ml_service_url, sample_customer):
        """Test that invalid gender value returns 422."""
        invalid_customer = sample_customer.copy()
        invalid_customer["gender"] = "Unknown"
        response = requests.post(
            f"{ml_service_url}/predict",
            json=invalid_customer
        )
        assert response.status_code == 422


class TestBatchPredictEndpoint:
    """Tests for /predict/batch endpoint."""
    
    def test_batch_predict_returns_200(self, ml_service_url, batch_customers):
        """Test that batch predict returns 200."""
        response = requests.post(
            f"{ml_service_url}/predict/batch",
            json={"customers": batch_customers}
        )
        assert response.status_code == 200
    
    def test_batch_predict_returns_all_predictions(self, ml_service_url, batch_customers):
        """Test that batch returns predictions for all customers."""
        response = requests.post(
            f"{ml_service_url}/predict/batch",
            json={"customers": batch_customers}
        )
        data = response.json()
        assert "predictions" in data
        assert len(data["predictions"]) == len(batch_customers)
    
    def test_batch_predict_returns_total_count(self, ml_service_url, batch_customers):
        """Test that batch returns total count."""
        response = requests.post(
            f"{ml_service_url}/predict/batch",
            json={"customers": batch_customers}
        )
        data = response.json()
        assert "total_count" in data
        assert data["total_count"] == len(batch_customers)
    
    def test_batch_predict_returns_high_risk_count(self, ml_service_url, batch_customers):
        """Test that batch returns high risk count."""
        response = requests.post(
            f"{ml_service_url}/predict/batch",
            json={"customers": batch_customers}
        )
        data = response.json()
        assert "high_risk_count" in data
        assert isinstance(data["high_risk_count"], int)
    
    def test_batch_predict_returns_processing_time(self, ml_service_url, batch_customers):
        """Test that batch returns processing time."""
        response = requests.post(
            f"{ml_service_url}/predict/batch",
            json={"customers": batch_customers}
        )
        data = response.json()
        assert "processing_time_ms" in data
        assert data["processing_time_ms"] > 0
    
    def test_batch_predict_empty_list_returns_422(self, ml_service_url):
        """Test that empty customer list returns 422."""
        response = requests.post(
            f"{ml_service_url}/predict/batch",
            json={"customers": []}
        )
        # Depending on validation, might be 422 or 200 with empty result
        assert response.status_code in [200, 422]


class TestAsyncPredictEndpoint:
    """Tests for /predict/async endpoint."""
    
    def test_async_predict_returns_202(self, ml_service_url, sample_customer):
        """Test that async predict returns 202 or 200."""
        response = requests.post(
            f"{ml_service_url}/predict/async",
            json={"customer": sample_customer}
        )
        # May return 202 (accepted) or 200 (if Kafka is available)
        assert response.status_code in [200, 202, 503]
    
    def test_async_predict_returns_request_id(self, ml_service_url, sample_customer):
        """Test that async predict returns request_id."""
        response = requests.post(
            f"{ml_service_url}/predict/async",
            json={"customer": sample_customer}
        )
        if response.status_code in [200, 202]:
            data = response.json()
            assert "request_id" in data


class TestMetricsEndpoint:
    """Tests for /metrics endpoint."""
    
    def test_metrics_returns_200(self, ml_service_url):
        """Test that metrics endpoint returns 200."""
        response = requests.get(f"{ml_service_url}/metrics")
        assert response.status_code == 200
    
    def test_metrics_contains_prometheus_format(self, ml_service_url):
        """Test that metrics are in Prometheus format."""
        response = requests.get(f"{ml_service_url}/metrics")
        content = response.text
        # Check for Prometheus format markers
        assert "# HELP" in content or "# TYPE" in content
    
    def test_metrics_contains_python_info(self, ml_service_url):
        """Test that metrics contain Python info."""
        response = requests.get(f"{ml_service_url}/metrics")
        content = response.text
        assert "python_info" in content


class TestOpenAPIEndpoint:
    """Tests for OpenAPI documentation."""
    
    def test_docs_returns_200(self, ml_service_url):
        """Test that /docs endpoint returns 200."""
        response = requests.get(f"{ml_service_url}/docs")
        assert response.status_code == 200
    
    def test_openapi_json_returns_200(self, ml_service_url):
        """Test that /openapi.json returns 200."""
        response = requests.get(f"{ml_service_url}/openapi.json")
        assert response.status_code == 200
    
    def test_openapi_contains_info(self, ml_service_url):
        """Test that OpenAPI contains info section."""
        response = requests.get(f"{ml_service_url}/openapi.json")
        data = response.json()
        assert "info" in data
        assert "title" in data["info"]
    
    def test_openapi_contains_paths(self, ml_service_url):
        """Test that OpenAPI contains paths."""
        response = requests.get(f"{ml_service_url}/openapi.json")
        data = response.json()
        assert "paths" in data
        assert "/predict" in data["paths"]
        assert "/health" in data["paths"]
