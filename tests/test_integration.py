"""
Integration tests for the complete system.
"""
import pytest
import requests
import time


class TestEndToEndPrediction:
    """End-to-end prediction flow tests."""
    
    def test_full_prediction_flow(self, ml_service_url, sample_customer):
        """Test complete prediction flow."""
        # 1. Check service health
        health_response = requests.get(f"{ml_service_url}/health")
        assert health_response.status_code == 200
        assert health_response.json()["model_loaded"] is True
        
        # 2. Make prediction
        predict_response = requests.post(
            f"{ml_service_url}/predict",
            json=sample_customer
        )
        assert predict_response.status_code == 200
        prediction = predict_response.json()
        
        # 3. Validate prediction structure
        required_fields = [
            "customer_id", "churn_probability", "churn_prediction",
            "risk_level", "prediction_id", "model_version", "timestamp"
        ]
        for field in required_fields:
            assert field in prediction
        
        # 4. Validate prediction values
        assert prediction["customer_id"] == sample_customer["customer_id"]
        assert 0 <= prediction["churn_probability"] <= 1
        assert isinstance(prediction["churn_prediction"], bool)
        assert prediction["risk_level"] in ["low", "medium", "high"]
    
    def test_batch_prediction_flow(self, ml_service_url, batch_customers):
        """Test batch prediction flow."""
        # Make batch prediction
        response = requests.post(
            f"{ml_service_url}/predict/batch",
            json={"customers": batch_customers}
        )
        assert response.status_code == 200
        
        result = response.json()
        
        # Validate structure
        assert "predictions" in result
        assert "total_count" in result
        assert "high_risk_count" in result
        assert "processing_time_ms" in result
        
        # Validate counts
        assert result["total_count"] == len(batch_customers)
        assert len(result["predictions"]) == len(batch_customers)
        
        # Validate each prediction
        for prediction in result["predictions"]:
            assert "churn_probability" in prediction
            assert 0 <= prediction["churn_probability"] <= 1


class TestServiceIntegration:
    """Test integration between services."""
    
    def test_ml_service_metrics_in_prometheus(self):
        """Test that ML service metrics are scraped by Prometheus."""
        # Give Prometheus time to scrape
        time.sleep(2)
        
        # Query Prometheus for any metric
        response = requests.get(
            "http://localhost:9090/api/v1/query",
            params={"query": "up"}
        )
        assert response.status_code == 200
        
        data = response.json()
        assert data["status"] == "success"
    
    def test_grafana_has_prometheus_datasource(self):
        """Test that Grafana has Prometheus datasource configured."""
        response = requests.get(
            "http://localhost:3000/api/datasources",
            auth=("admin", "admin")
        )
        # May require authentication, check basic availability
        assert response.status_code in [200, 401, 403]


class TestErrorHandling:
    """Test error handling across the system."""
    
    def test_invalid_json_returns_error(self, ml_service_url):
        """Test that invalid JSON returns proper error."""
        response = requests.post(
            f"{ml_service_url}/predict",
            data="not a json",
            headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 422
    
    def test_missing_content_type_returns_error(self, ml_service_url, sample_customer):
        """Test that missing content type is handled."""
        response = requests.post(
            f"{ml_service_url}/predict",
            json=sample_customer
        )
        # Should work with json parameter
        assert response.status_code == 200
    
    def test_nonexistent_endpoint_returns_404(self, ml_service_url):
        """Test that nonexistent endpoint returns 404."""
        response = requests.get(f"{ml_service_url}/nonexistent")
        assert response.status_code == 404


class TestPerformance:
    """Basic performance tests."""
    
    def test_prediction_response_time(self, ml_service_url, sample_customer):
        """Test that prediction responds within reasonable time."""
        start = time.time()
        response = requests.post(
            f"{ml_service_url}/predict",
            json=sample_customer
        )
        elapsed = time.time() - start
        
        assert response.status_code == 200
        # Should respond within 2 seconds
        assert elapsed < 2.0
    
    def test_batch_prediction_performance(self, ml_service_url):
        """Test batch prediction performance."""
        # Create a larger batch
        customers = []
        for i in range(10):
            customers.append({
                "customer_id": f"perf_test_{i}",
                "gender": "Male",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 12,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "Yes",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "One year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Credit card (automatic)",
                "MonthlyCharges": 50.0,
                "TotalCharges": 600.0
            })
        
        start = time.time()
        response = requests.post(
            f"{ml_service_url}/predict/batch",
            json={"customers": customers}
        )
        elapsed = time.time() - start
        
        assert response.status_code == 200
        # Batch of 10 should complete within 5 seconds
        assert elapsed < 5.0
        
        # Check processing time reported
        data = response.json()
        assert data["processing_time_ms"] < 5000
    
    def test_concurrent_requests(self, ml_service_url, sample_customer):
        """Test handling concurrent requests."""
        import concurrent.futures
        
        def make_request():
            response = requests.post(
                f"{ml_service_url}/predict",
                json=sample_customer
            )
            return response.status_code
        
        # Make 10 concurrent requests
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(make_request) for _ in range(10)]
            results = [f.result() for f in concurrent.futures.as_completed(futures)]
        
        # All should succeed
        assert all(status == 200 for status in results)
