"""
Offline model training script for Churn Prediction.

This script trains a CatBoost model on the Telco Customer Churn dataset
and saves the model artifacts for use by the ML service.

Usage:
    python train.py [--data-path PATH] [--output-dir PATH]
"""
import os
import json
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, auc,
    classification_report, confusion_matrix
)


def load_data(data_path: str = None) -> pd.DataFrame:
    """
    Load Telco Customer Churn dataset.
    
    If data_path is not provided, generates synthetic data for demo.
    """
    if data_path and Path(data_path).exists():
        print(f"Loading data from {data_path}")
        df = pd.read_csv(data_path)
        return df
    
    print("Generating synthetic data for demo...")
    np.random.seed(42)
    n_samples = 5000
    
    data = {
        'customerID': [f'CUST-{i:05d}' for i in range(n_samples)],
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'SeniorCitizen': np.random.choice([0, 1], n_samples, p=[0.84, 0.16]),
        'Partner': np.random.choice(['Yes', 'No'], n_samples),
        'Dependents': np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7]),
        'tenure': np.random.randint(0, 72, n_samples),
        'PhoneService': np.random.choice(['Yes', 'No'], n_samples, p=[0.9, 0.1]),
        'MultipleLines': np.random.choice(['Yes', 'No', 'No phone service'], n_samples),
        'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples, p=[0.34, 0.44, 0.22]),
        'OnlineSecurity': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'OnlineBackup': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'DeviceProtection': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'TechSupport': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'StreamingTV': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'StreamingMovies': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, p=[0.55, 0.21, 0.24]),
        'PaperlessBilling': np.random.choice(['Yes', 'No'], n_samples, p=[0.59, 0.41]),
        'PaymentMethod': np.random.choice([
            'Electronic check', 'Mailed check', 
            'Bank transfer (automatic)', 'Credit card (automatic)'
        ], n_samples, p=[0.34, 0.23, 0.22, 0.21]),
        'MonthlyCharges': np.random.uniform(18, 118, n_samples).round(2),
        'TotalCharges': np.random.uniform(18, 8600, n_samples).round(2)
    }
    
    df = pd.DataFrame(data)
    
    # Generate realistic churn labels
    churn_prob = 0.15 + \
        0.25 * (df['Contract'] == 'Month-to-month').astype(float) + \
        0.15 * (df['tenure'] < 12).astype(float) + \
        0.10 * (df['PaymentMethod'] == 'Electronic check').astype(float) + \
        0.10 * (df['InternetService'] == 'Fiber optic').astype(float) + \
        0.05 * (df['SeniorCitizen'] == 1).astype(float) + \
        0.05 * (df['PaperlessBilling'] == 'Yes').astype(float) - \
        0.15 * (df['tenure'] > 48).astype(float) - \
        0.10 * (df['Contract'] == 'Two year').astype(float) - \
        0.05 * (df['TechSupport'] == 'Yes').astype(float) - \
        0.05 * (df['OnlineSecurity'] == 'Yes').astype(float)
    
    churn_prob = np.clip(churn_prob, 0.05, 0.95)
    df['Churn'] = (np.random.random(n_samples) < churn_prob).astype(int)
    df['Churn'] = df['Churn'].map({0: 'No', 1: 'Yes'})
    
    return df


def preprocess_data(df: pd.DataFrame) -> tuple:
    """Preprocess data for training."""
    # Define feature columns
    feature_cols = [
        'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
        'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
        'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
        'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
        'MonthlyCharges', 'TotalCharges'
    ]
    
    # Define categorical features
    categorical_features = [
        'gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
        'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
        'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
        'PaperlessBilling', 'PaymentMethod'
    ]
    
    X = df[feature_cols].copy()
    y = (df['Churn'] == 'Yes').astype(int)
    
    # Handle TotalCharges
    X['TotalCharges'] = pd.to_numeric(X['TotalCharges'], errors='coerce')
    X['TotalCharges'].fillna(X['TotalCharges'].median(), inplace=True)
    
    return X, y, feature_cols, categorical_features


def train_model(X_train, y_train, X_test, y_test, cat_features):
    """Train CatBoost model."""
    model = CatBoostClassifier(
        iterations=500,
        depth=6,
        learning_rate=0.05,
        loss_function='Logloss',
        eval_metric='AUC',
        random_seed=42,
        verbose=100,
        early_stopping_rounds=50,
        l2_leaf_reg=3,
        border_count=128
    )
    
    model.fit(
        X_train, y_train,
        cat_features=cat_features,
        eval_set=(X_test, y_test),
        verbose=100
    )
    
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate model and return metrics."""
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba)
    pr_auc = auc(recall, precision)
    
    # Find optimal threshold
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5
    
    print("\n" + "="*50)
    print("Model Evaluation Results")
    print("="*50)
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC: {pr_auc:.4f}")
    print(f"Optimal Threshold: {optimal_threshold:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Retain', 'Churn']))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': model.feature_names_,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 Feature Importances:")
    print(feature_importance.head(10).to_string(index=False))
    
    return {
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'optimal_threshold': optimal_threshold,
        'feature_importance': feature_importance.to_dict('records')
    }


def save_model(model, metrics, feature_cols, cat_features, output_dir):
    """Save model and metadata."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save model
    model_path = output_path / "churn_model.cbm"
    model.save_model(str(model_path))
    print(f"\nModel saved to {model_path}")
    
    # Save metadata
    version = datetime.now().strftime("%Y%m%d_%H%M%S")
    metadata = {
        "model_name": "churn_catboost",
        "model_version": version,
        "trained_at": datetime.utcnow().isoformat(),
        "feature_names": feature_cols,
        "categorical_features": cat_features,
        "roc_auc": metrics['roc_auc'],
        "pr_auc": metrics['pr_auc'],
        "threshold": metrics['optimal_threshold'],
        "feature_importance": metrics['feature_importance'][:10]
    }
    
    metadata_path = output_path / "model_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to {metadata_path}")
    
    return version


def main():
    parser = argparse.ArgumentParser(description='Train Churn Prediction Model')
    parser.add_argument('--data-path', type=str, default=None,
                        help='Path to CSV data file')
    parser.add_argument('--output-dir', type=str, default='../ml_service/models',
                        help='Output directory for model artifacts')
    parser.add_argument('--test-size', type=float, default=0.2,
                        help='Test set size')
    args = parser.parse_args()
    
    print("="*50)
    print("Churn Prediction Model Training")
    print("="*50)
    
    # Load data
    df = load_data(args.data_path)
    print(f"Loaded {len(df)} samples")
    print(f"Churn rate: {(df['Churn'] == 'Yes').mean():.2%}")
    
    # Preprocess
    X, y, feature_cols, cat_features = preprocess_data(df)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
    
    # Train model
    print("\nTraining model...")
    model = train_model(X_train, y_train, X_test, y_test, cat_features)
    
    # Evaluate
    metrics = evaluate_model(model, X_test, y_test)
    
    # Save
    version = save_model(model, metrics, feature_cols, cat_features, args.output_dir)
    
    print("\n" + "="*50)
    print(f"Training complete! Model version: {version}")
    print("="*50)


if __name__ == "__main__":
    main()
