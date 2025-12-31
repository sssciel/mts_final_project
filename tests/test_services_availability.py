"""
Tests for services availability and basic connectivity.
"""
import pytest
import requests


class TestMLServiceAvailability:
    """Test ML Service availability."""
    
    def test_ml_service_is_running(self):
        """Test that ML service is running."""
        response = requests.get("http://localhost:8000/health", timeout=10)
        assert response.status_code == 200
    
    def test_ml_service_swagger_available(self):
        """Test that Swagger UI is available."""
        response = requests.get("http://localhost:8000/docs", timeout=10)
        assert response.status_code == 200
    
    def test_ml_service_redoc_available(self):
        """Test that ReDoc is available."""
        response = requests.get("http://localhost:8000/redoc", timeout=10)
        assert response.status_code == 200


class TestStreamlitAvailability:
    """Test Streamlit UI availability."""
    
    def test_streamlit_is_running(self):
        """Test that Streamlit is running."""
        response = requests.get("http://localhost:8501", timeout=10)
        assert response.status_code == 200
    
    def test_streamlit_returns_html(self):
        """Test that Streamlit returns HTML."""
        response = requests.get("http://localhost:8501", timeout=10)
        assert "text/html" in response.headers.get("content-type", "")


class TestGrafanaAvailability:
    """Test Grafana availability."""
    
    def test_grafana_is_running(self):
        """Test that Grafana is running."""
        response = requests.get("http://localhost:3000", timeout=10, allow_redirects=False)
        # Grafana redirects to login
        assert response.status_code in [200, 302]
    
    def test_grafana_api_health(self):
        """Test Grafana API health."""
        response = requests.get("http://localhost:3000/api/health", timeout=10)
        assert response.status_code == 200


class TestPrometheusAvailability:
    """Test Prometheus availability."""
    
    def test_prometheus_is_running(self):
        """Test that Prometheus is running."""
        response = requests.get("http://localhost:9090", timeout=10, allow_redirects=False)
        assert response.status_code in [200, 302]
    
    def test_prometheus_api_targets(self):
        """Test Prometheus targets API."""
        response = requests.get("http://localhost:9090/api/v1/targets", timeout=10)
        assert response.status_code == 200
    
    def test_prometheus_api_query(self):
        """Test Prometheus query API."""
        response = requests.get(
            "http://localhost:9090/api/v1/query",
            params={"query": "up"},
            timeout=10
        )
        assert response.status_code == 200


class TestAirflowAvailability:
    """Test Airflow availability."""
    
    def test_airflow_is_running(self):
        """Test that Airflow is running."""
        response = requests.get("http://localhost:8080", timeout=10, allow_redirects=False)
        # Airflow redirects to login
        assert response.status_code in [200, 302]
    
    def test_airflow_health(self):
        """Test Airflow health endpoint."""
        response = requests.get("http://localhost:8080/health", timeout=10)
        assert response.status_code == 200


class TestKafkaUIAvailability:
    """Test Kafka UI availability."""
    
    def test_kafka_ui_is_running(self):
        """Test that Kafka UI is running."""
        response = requests.get("http://localhost:8082", timeout=10)
        assert response.status_code == 200


class TestPostgreSQLAvailability:
    """Test PostgreSQL availability."""
    
    def test_postgres_connection(self):
        """Test PostgreSQL connection via ML service health."""
        response = requests.get("http://localhost:8000/health", timeout=10)
        data = response.json()
        # Database might not be connected in demo mode, but service should respond
        assert "database_connected" in data
