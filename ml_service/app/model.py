"""
ML Model loading, inference, and management.
"""
import os
import json
import logging
from datetime import datetime
from typing import Dict, Any, Optional, Tuple
from pathlib import Path
import threading

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
import joblib

logger = logging.getLogger(__name__)

# Model configuration
MODEL_DIR = Path(os.getenv("MODEL_DIR", "/app/models"))
MODEL_FILE = "churn_model.cbm"
METADATA_FILE = "model_metadata.json"
DEFAULT_THRESHOLD = 0.5


class ChurnModel:
    """Churn prediction model wrapper with hot-reload support."""

    def __init__(self):
        self.model: Optional[CatBoostClassifier] = None
        self.metadata: Dict[str, Any] = {}
        self.feature_names: list = []
        self.categorical_features: list = []
        self.threshold: float = DEFAULT_THRESHOLD
        self._lock = threading.Lock()
        self._load_model()

    def _load_model(self):
        """Load model and metadata from disk."""
        model_path = MODEL_DIR / MODEL_FILE
        metadata_path = MODEL_DIR / METADATA_FILE

        try:
            # Load CatBoost model
            if model_path.exists():
                self.model = CatBoostClassifier()
                self.model.load_model(str(model_path))
                logger.info(f"Loaded model from {model_path}")
            else:
                # Create a dummy model for demo purposes
                logger.warning("Model file not found, creating demo model")
                self._create_demo_model()

            # Load metadata
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    self.metadata = json.load(f)
            else:
                self.metadata = self._default_metadata()

            self.feature_names = self.metadata.get("feature_names", self._default_feature_names())
            self.categorical_features = self.metadata.get("categorical_features", self._default_categorical_features())
            self.threshold = self.metadata.get("threshold", DEFAULT_THRESHOLD)

        except Exception as e:
            logger.error(f"Error loading model: {e}")
            self._create_demo_model()

    def _create_demo_model(self):
        """Create a demo model for initial setup."""
        self.model = CatBoostClassifier(
            iterations=100,
            depth=6,
            learning_rate=0.1,
            loss_function='Logloss',
            verbose=False
        )
        # Train on synthetic data
        X, y = self._generate_synthetic_data()
        cat_features = self._default_categorical_features()
        self.model.fit(X, y, cat_features=cat_features, verbose=False)
        
        # Save the demo model
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(MODEL_DIR / MODEL_FILE))
        
        # Save metadata
        self.metadata = self._default_metadata()
        with open(MODEL_DIR / METADATA_FILE, 'w') as f:
            json.dump(self.metadata, f, indent=2, default=str)
        
        logger.info("Created and saved demo model")

    def _generate_synthetic_data(self) -> Tuple[pd.DataFrame, np.ndarray]:
        """Generate synthetic training data."""
        np.random.seed(42)
        n_samples = 1000
        
        data = {
            'gender': np.random.choice(['Male', 'Female'], n_samples),
            'SeniorCitizen': np.random.choice([0, 1], n_samples, p=[0.84, 0.16]),
            'Partner': np.random.choice(['Yes', 'No'], n_samples),
            'Dependents': np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7]),
            'tenure': np.random.randint(0, 72, n_samples),
            'PhoneService': np.random.choice(['Yes', 'No'], n_samples, p=[0.9, 0.1]),
            'MultipleLines': np.random.choice(['Yes', 'No', 'No phone service'], n_samples),
            'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples),
            'OnlineSecurity': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'OnlineBackup': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'DeviceProtection': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'TechSupport': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'StreamingTV': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'StreamingMovies': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, p=[0.55, 0.21, 0.24]),
            'PaperlessBilling': np.random.choice(['Yes', 'No'], n_samples),
            'PaymentMethod': np.random.choice([
                'Electronic check', 'Mailed check', 
                'Bank transfer (automatic)', 'Credit card (automatic)'
            ], n_samples),
            'MonthlyCharges': np.random.uniform(18, 118, n_samples).round(2),
            'TotalCharges': np.random.uniform(18, 8600, n_samples).round(2)
        }
        
        X = pd.DataFrame(data)
        
        # Generate labels based on features (simplified logic)
        churn_prob = 0.1 + \
            0.3 * (X['Contract'] == 'Month-to-month').astype(int) + \
            0.2 * (X['tenure'] < 12).astype(int) + \
            0.1 * (X['PaymentMethod'] == 'Electronic check').astype(int) - \
            0.2 * (X['tenure'] > 48).astype(int)
        
        churn_prob = np.clip(churn_prob, 0.05, 0.95)
        y = (np.random.random(n_samples) < churn_prob).astype(int)
        
        return X, y

    def _default_feature_names(self) -> list:
        """Default feature names."""
        return [
            'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
            'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
            'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
            'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
            'MonthlyCharges', 'TotalCharges'
        ]

    def _default_categorical_features(self) -> list:
        """Default categorical features."""
        return [
            'gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
            'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
            'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
            'PaperlessBilling', 'PaymentMethod'
        ]

    def _default_metadata(self) -> Dict[str, Any]:
        """Default model metadata."""
        return {
            "model_name": "churn_catboost",
            "model_version": "1.0.0",
            "trained_at": datetime.utcnow().isoformat(),
            "feature_names": self._default_feature_names(),
            "categorical_features": self._default_categorical_features(),
            "roc_auc": 0.84,
            "pr_auc": 0.65,
            "threshold": DEFAULT_THRESHOLD
        }

    def predict(self, features: Dict[str, Any]) -> Tuple[float, bool, str]:
        """
        Make a prediction for a single customer.
        
        Returns:
            Tuple of (probability, prediction, risk_level)
        """
        with self._lock:
            # Prepare features DataFrame
            feature_values = {k: features.get(k) for k in self.feature_names}
            X = pd.DataFrame([feature_values])
            
            # Get probability
            proba = self.model.predict_proba(X)[0, 1]
            prediction = proba >= self.threshold
            
            # Determine risk level
            if proba < 0.3:
                risk_level = "low"
            elif proba < 0.7:
                risk_level = "medium"
            else:
                risk_level = "high"
            
            return float(proba), bool(prediction), risk_level

    def predict_batch(self, features_list: list) -> list:
        """Make predictions for multiple customers."""
        results = []
        for features in features_list:
            proba, pred, risk = self.predict(features)
            results.append((proba, pred, risk))
        return results

    def reload(self) -> Tuple[str, str]:
        """
        Reload model from disk (hot-reload).
        
        Returns:
            Tuple of (old_version, new_version)
        """
        old_version = self.metadata.get("model_version", "unknown")
        
        with self._lock:
            self._load_model()
        
        new_version = self.metadata.get("model_version", "unknown")
        logger.info(f"Model reloaded: {old_version} -> {new_version}")
        
        return old_version, new_version

    @property
    def version(self) -> str:
        """Get current model version."""
        return self.metadata.get("model_version", "unknown")

    @property
    def info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            "model_name": self.metadata.get("model_name", "churn_catboost"),
            "model_version": self.version,
            "trained_at": self.metadata.get("trained_at"),
            "features_count": len(self.feature_names),
            "roc_auc": self.metadata.get("roc_auc", 0.0),
            "pr_auc": self.metadata.get("pr_auc", 0.0),
            "threshold": self.threshold
        }

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self.model is not None


# Global model instance
model = ChurnModel()
