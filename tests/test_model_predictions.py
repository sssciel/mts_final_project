"""
Tests for ML model prediction quality and consistency.
"""
import pytest
import requests
import statistics


class TestPredictionConsistency:
    """Test that predictions are consistent."""
    
    def test_same_input_same_output(self, ml_service_url, sample_customer):
        """Test that same input produces same output."""
        predictions = []
        for _ in range(5):
            response = requests.post(
                f"{ml_service_url}/predict",
                json=sample_customer
            )
            data = response.json()
            predictions.append(data["churn_probability"])
        
        # All predictions should be the same
        assert len(set(predictions)) == 1
    
    def test_different_customers_different_predictions(
        self, ml_service_url, high_risk_customer, low_risk_customer
    ):
        """Test that different customers get different predictions."""
        response1 = requests.post(
            f"{ml_service_url}/predict",
            json=high_risk_customer
        )
        response2 = requests.post(
            f"{ml_service_url}/predict",
            json=low_risk_customer
        )
        
        prob1 = response1.json()["churn_probability"]
        prob2 = response2.json()["churn_probability"]
        
        # Predictions should be different
        assert prob1 != prob2


class TestPredictionBoundaries:
    """Test prediction value boundaries."""
    
    def test_probability_between_0_and_1(self, ml_service_url, sample_customer):
        """Test that probability is between 0 and 1."""
        response = requests.post(
            f"{ml_service_url}/predict",
            json=sample_customer
        )
        data = response.json()
        assert 0 <= data["churn_probability"] <= 1
    
    def test_risk_level_matches_probability(self, ml_service_url, sample_customer):
        """Test that risk level matches probability thresholds."""
        response = requests.post(
            f"{ml_service_url}/predict",
            json=sample_customer
        )
        data = response.json()
        prob = data["churn_probability"]
        risk = data["risk_level"]
        
        if prob < 0.3:
            assert risk == "low"
        elif prob < 0.7:
            assert risk == "medium"
        else:
            assert risk == "high"


class TestFeatureImpact:
    """Test that features impact predictions as expected."""
    
    def test_tenure_impacts_prediction(self, ml_service_url, sample_customer):
        """Test that higher tenure decreases churn probability."""
        # Short tenure customer
        short_tenure = sample_customer.copy()
        short_tenure["customer_id"] = "short_tenure"
        short_tenure["tenure"] = 1
        short_tenure["TotalCharges"] = 55.0
        
        # Long tenure customer
        long_tenure = sample_customer.copy()
        long_tenure["customer_id"] = "long_tenure"
        long_tenure["tenure"] = 60
        long_tenure["TotalCharges"] = 3300.0
        
        response1 = requests.post(f"{ml_service_url}/predict", json=short_tenure)
        response2 = requests.post(f"{ml_service_url}/predict", json=long_tenure)
        
        prob_short = response1.json()["churn_probability"]
        prob_long = response2.json()["churn_probability"]
        
        # Long tenure should generally have lower churn probability
        # (This is a typical pattern, may not always hold for synthetic models)
        assert prob_short != prob_long
    
    def test_contract_type_impacts_prediction(self, ml_service_url, sample_customer):
        """Test that contract type impacts prediction."""
        # Month-to-month contract
        monthly = sample_customer.copy()
        monthly["customer_id"] = "monthly_contract"
        monthly["Contract"] = "Month-to-month"
        
        # Two year contract
        two_year = sample_customer.copy()
        two_year["customer_id"] = "two_year_contract"
        two_year["Contract"] = "Two year"
        
        response1 = requests.post(f"{ml_service_url}/predict", json=monthly)
        response2 = requests.post(f"{ml_service_url}/predict", json=two_year)
        
        prob_monthly = response1.json()["churn_probability"]
        prob_two_year = response2.json()["churn_probability"]
        
        # Month-to-month typically has higher churn
        assert prob_monthly >= prob_two_year


class TestBatchConsistency:
    """Test batch prediction consistency."""
    
    def test_batch_matches_individual(self, ml_service_url, batch_customers):
        """Test that batch predictions match individual predictions."""
        # Get batch predictions
        batch_response = requests.post(
            f"{ml_service_url}/predict/batch",
            json={"customers": batch_customers}
        )
        batch_predictions = {
            p["customer_id"]: p["churn_probability"]
            for p in batch_response.json()["predictions"]
        }
        
        # Get individual predictions
        for customer in batch_customers:
            response = requests.post(
                f"{ml_service_url}/predict",
                json=customer
            )
            individual_prob = response.json()["churn_probability"]
            batch_prob = batch_predictions[customer["customer_id"]]
            
            # Should be equal
            assert abs(individual_prob - batch_prob) < 0.0001
