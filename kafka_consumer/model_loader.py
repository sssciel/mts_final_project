"""
Model loader for Kafka consumer.
"""
import os
import json
import logging
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

import pandas as pd
from catboost import CatBoostClassifier
import numpy as np

logger = logging.getLogger(__name__)

MODEL_DIR = Path(os.getenv("MODEL_DIR", "/app/models"))
MODEL_FILE = "churn_model.cbm"
METADATA_FILE = "model_metadata.json"


class ChurnModelLoader:
    """Load and use churn prediction model."""

    def __init__(self):
        self.model: Optional[CatBoostClassifier] = None
        self.metadata: Dict[str, Any] = {}
        self.threshold: float = 0.5
        self._load_model()

    def _load_model(self):
        """Load model from disk."""
        model_path = MODEL_DIR / MODEL_FILE
        metadata_path = MODEL_DIR / METADATA_FILE

        try:
            if model_path.exists():
                self.model = CatBoostClassifier()
                self.model.load_model(str(model_path))
                logger.info(f"Loaded model from {model_path}")

            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    self.metadata = json.load(f)
                self.threshold = self.metadata.get("threshold", 0.5)
            else:
                self.metadata = {"model_version": "1.0.0", "threshold": 0.5}

        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise

    def predict(self, features: Dict[str, Any]) -> Tuple[float, bool, str]:
        """Make prediction."""
        if self.model is None:
            raise RuntimeError("Model not loaded")

        feature_names = self.metadata.get("feature_names", [
            'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
            'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
            'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
            'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
            'MonthlyCharges', 'TotalCharges'
        ])

        feature_values = {k: features.get(k) for k in feature_names}
        X = pd.DataFrame([feature_values])

        proba = self.model.predict_proba(X)[0, 1]
        prediction = proba >= self.threshold

        if proba < 0.3:
            risk_level = "low"
        elif proba < 0.7:
            risk_level = "medium"
        else:
            risk_level = "high"

        return float(proba), bool(prediction), risk_level

    @property
    def version(self) -> str:
        return self.metadata.get("model_version", "unknown")
