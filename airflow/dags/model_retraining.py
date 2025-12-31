"""
Airflow DAG for Model Retraining.

This DAG:
1. Checks if model retraining is needed (based on metrics drift)
2. Loads training data
3. Retrains the model
4. Evaluates the new model
5. Deploys the new model (hot-reload)
"""
from datetime import datetime, timedelta
import json
import os
import requests
import pandas as pd
import numpy as np
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator
from sqlalchemy import create_engine, text

# Configuration
DATABASE_URL = "postgresql://churn_user:churn_password@postgres:5432/churn_db"
ML_SERVICE_URL = "http://ml_service:8000"
MODEL_DIR = Path("/opt/airflow/models")

default_args = {
    'owner': 'mlops',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}


def check_retraining_needed(**context):
    """
    Check if model retraining is needed.
    Returns 'retrain_model' if retraining is needed, 'skip_retraining' otherwise.
    """
    engine = create_engine(DATABASE_URL)
    
    with engine.connect() as conn:
        # Check prediction volume
        query = text("""
            SELECT COUNT(*) 
            FROM predictions 
            WHERE created_at > NOW() - INTERVAL '7 days'
        """)
        result = conn.execute(query)
        recent_predictions = result.scalar() or 0
        
        # Check if we have enough new data (at least 100 predictions)
        if recent_predictions < 100:
            print(f"Not enough recent predictions ({recent_predictions}), skipping retraining")
            return 'skip_retraining'
        
        # Check for prediction drift (compare avg probability last week vs previous week)
        drift_query = text("""
            WITH last_week AS (
                SELECT AVG(churn_probability) as avg_prob
                FROM predictions
                WHERE created_at > NOW() - INTERVAL '7 days'
            ),
            prev_week AS (
                SELECT AVG(churn_probability) as avg_prob
                FROM predictions
                WHERE created_at BETWEEN NOW() - INTERVAL '14 days' AND NOW() - INTERVAL '7 days'
            )
            SELECT 
                ABS(COALESCE(last_week.avg_prob, 0) - COALESCE(prev_week.avg_prob, 0)) as drift
            FROM last_week, prev_week
        """)
        result = conn.execute(drift_query)
        drift = result.scalar() or 0
        
        # If drift > 0.1, trigger retraining
        if drift > 0.1:
            print(f"Prediction drift detected ({drift:.3f}), triggering retraining")
            return 'retrain_model'
        
        # Weekly retraining on Sundays
        if datetime.now().weekday() == 6:
            print("Weekly scheduled retraining (Sunday)")
            return 'retrain_model'
        
        print(f"No retraining needed (drift: {drift:.3f}, predictions: {recent_predictions})")
        return 'skip_retraining'


def retrain_model(**context):
    """Retrain the churn prediction model."""
    from catboost import CatBoostClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
    
    print("Starting model retraining...")
    
    # Generate synthetic training data (in production, load from database/data warehouse)
    np.random.seed(int(datetime.now().timestamp()) % 2**32)
    n_samples = 2000
    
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
    
    # Generate labels based on features
    churn_prob = 0.1 + \
        0.3 * (X['Contract'] == 'Month-to-month').astype(int) + \
        0.2 * (X['tenure'] < 12).astype(int) + \
        0.1 * (X['PaymentMethod'] == 'Electronic check').astype(int) - \
        0.2 * (X['tenure'] > 48).astype(int)
    
    churn_prob = np.clip(churn_prob, 0.05, 0.95)
    y = (np.random.random(n_samples) < churn_prob).astype(int)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Define categorical features
    cat_features = [
        'gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
        'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
        'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
        'PaperlessBilling', 'PaymentMethod'
    ]
    
    # Train model
    model = CatBoostClassifier(
        iterations=200,
        depth=6,
        learning_rate=0.1,
        loss_function='Logloss',
        eval_metric='AUC',
        random_seed=42,
        verbose=False
    )
    
    model.fit(
        X_train, y_train,
        cat_features=cat_features,
        eval_set=(X_test, y_test),
        early_stopping_rounds=20,
        verbose=False
    )
    
    # Evaluate model
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    pr_auc = auc(recall, precision)
    
    print(f"Model trained: ROC-AUC={roc_auc:.4f}, PR-AUC={pr_auc:.4f}")
    
    # Generate new version
    new_version = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save model to shared volume
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "churn_model.cbm"
    model.save_model(str(model_path))
    
    # Save metadata
    metadata = {
        "model_name": "churn_catboost",
        "model_version": new_version,
        "trained_at": datetime.utcnow().isoformat(),
        "feature_names": list(X.columns),
        "categorical_features": cat_features,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "threshold": 0.5,
        "training_samples": len(X_train),
        "test_samples": len(X_test)
    }
    
    with open(MODEL_DIR / "model_metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Store metrics in database
    engine = create_engine(DATABASE_URL)
    with engine.connect() as conn:
        metrics = [
            (new_version, 'roc_auc', roc_auc),
            (new_version, 'pr_auc', pr_auc),
            (new_version, 'training_samples', len(X_train)),
        ]
        for version, name, value in metrics:
            insert_query = text("""
                INSERT INTO model_metrics (model_version, metric_name, metric_value)
                VALUES (:version, :name, :value)
            """)
            conn.execute(insert_query, {'version': version, 'name': name, 'value': value})
        conn.commit()
    
    # Store version in XCom for next task
    context['ti'].xcom_push(key='new_model_version', value=new_version)
    
    print(f"Model saved: version {new_version}")
    return new_version


def trigger_model_reload(**context):
    """Trigger hot-reload of the model in ML service."""
    new_version = context['ti'].xcom_pull(key='new_model_version', task_ids='retrain_model')
    
    try:
        response = requests.post(f"{ML_SERVICE_URL}/model/reload", timeout=30)
        response.raise_for_status()
        result = response.json()
        print(f"Model reload triggered: {result}")
        
        # Log the reload event
        engine = create_engine(DATABASE_URL)
        with engine.connect() as conn:
            insert_query = text("""
                INSERT INTO service_logs (level, message, endpoint)
                VALUES ('INFO', :message, '/model/reload')
            """)
            conn.execute(insert_query, {
                'message': f"Model reloaded to version {new_version}"
            })
            conn.commit()
        
        return result
    except Exception as e:
        print(f"Failed to trigger model reload: {e}")
        raise


def log_skip_retraining(**context):
    """Log that retraining was skipped."""
    print("Retraining skipped - no action needed")


# Define DAG
with DAG(
    dag_id='model_retraining',
    default_args=default_args,
    description='Automated model retraining pipeline with drift detection',
    schedule_interval='0 3 * * *',  # Run at 3 AM daily
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=['mlops', 'training', 'model'],
) as dag:
    
    start = EmptyOperator(task_id='start')
    
    check_retraining = BranchPythonOperator(
        task_id='check_retraining_needed',
        python_callable=check_retraining_needed,
    )
    
    retrain = PythonOperator(
        task_id='retrain_model',
        python_callable=retrain_model,
    )
    
    reload_model = PythonOperator(
        task_id='trigger_model_reload',
        python_callable=trigger_model_reload,
    )
    
    skip_retraining = PythonOperator(
        task_id='skip_retraining',
        python_callable=log_skip_retraining,
    )
    
    end = EmptyOperator(task_id='end', trigger_rule='none_failed_min_one_success')
    
    # Define task dependencies
    start >> check_retraining
    check_retraining >> retrain >> reload_model >> end
    check_retraining >> skip_retraining >> end
