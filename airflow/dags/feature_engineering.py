"""
Airflow DAG for Feature Engineering and ETL.

This DAG:
1. Loads raw customer data
2. Calculates derived features
3. Stores features in the database
4. Updates feature statistics for monitoring
"""
from datetime import datetime, timedelta
import json
import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.empty import EmptyOperator

# Configuration
DATABASE_URL = "postgresql://churn_user:churn_password@postgres:5432/churn_db"

default_args = {
    'owner': 'mlops',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}


def calculate_feature_stats(**context):
    """Calculate and store feature statistics from recent predictions."""
    engine = create_engine(DATABASE_URL)
    
    # Get recent predictions with features
    query = """
        SELECT features_json
        FROM predictions
        WHERE features_json IS NOT NULL
        AND created_at > NOW() - INTERVAL '24 hours'
        LIMIT 1000
    """
    
    with engine.connect() as conn:
        result = conn.execute(text(query))
        rows = result.fetchall()
    
    if not rows:
        print("No recent predictions with features found")
        return
    
    # Parse features
    features_list = []
    for row in rows:
        try:
            features = json.loads(row[0])
            features_list.append(features)
        except:
            continue
    
    if not features_list:
        print("No valid features to process")
        return
    
    df = pd.DataFrame(features_list)
    
    # Calculate stats for numerical features
    numerical_features = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']
    
    with engine.connect() as conn:
        for feature in numerical_features:
            if feature in df.columns:
                values = pd.to_numeric(df[feature], errors='coerce')
                
                stats = {
                    'feature_name': feature,
                    'mean_value': float(values.mean()) if not pd.isna(values.mean()) else 0,
                    'std_value': float(values.std()) if not pd.isna(values.std()) else 0,
                    'min_value': float(values.min()) if not pd.isna(values.min()) else 0,
                    'max_value': float(values.max()) if not pd.isna(values.max()) else 0,
                    'missing_count': int(values.isna().sum())
                }
                
                insert_query = text("""
                    INSERT INTO feature_stats (feature_name, mean_value, std_value, min_value, max_value, missing_count)
                    VALUES (:feature_name, :mean_value, :std_value, :min_value, :max_value, :missing_count)
                """)
                conn.execute(insert_query, stats)
        
        conn.commit()
    
    print(f"Calculated stats for {len(numerical_features)} features")


def calculate_daily_metrics(**context):
    """Calculate daily prediction metrics."""
    engine = create_engine(DATABASE_URL)
    
    with engine.connect() as conn:
        # Get yesterday's date
        yesterday = (datetime.now() - timedelta(days=1)).date()
        
        # Calculate metrics
        query = text("""
            SELECT 
                COUNT(*) as total_predictions,
                AVG(churn_probability) as avg_probability,
                SUM(CASE WHEN risk_level = 'high' THEN 1 ELSE 0 END) as high_risk_count,
                SUM(CASE WHEN churn_prediction THEN 1 ELSE 0 END)::float / COUNT(*)::float as churn_rate
            FROM predictions
            WHERE DATE(created_at) = :yesterday
        """)
        
        result = conn.execute(query, {'yesterday': str(yesterday)})
        row = result.fetchone()
        
        if row and row[0] > 0:
            # Store as model metrics
            metrics = [
                ('daily_predictions', float(row[0])),
                ('daily_avg_probability', float(row[1]) if row[1] else 0),
                ('daily_high_risk_count', float(row[2])),
                ('daily_churn_rate', float(row[3]) if row[3] else 0)
            ]
            
            for metric_name, metric_value in metrics:
                insert_query = text("""
                    INSERT INTO model_metrics (model_version, metric_name, metric_value)
                    VALUES ('daily', :metric_name, :metric_value)
                """)
                conn.execute(insert_query, {
                    'metric_name': f"{metric_name}_{yesterday}",
                    'metric_value': metric_value
                })
            
            conn.commit()
            print(f"Stored daily metrics for {yesterday}")
        else:
            print(f"No predictions found for {yesterday}")


def cleanup_old_logs(**context):
    """Clean up old service logs and feature stats."""
    engine = create_engine(DATABASE_URL)
    
    with engine.connect() as conn:
        # Delete logs older than 30 days
        delete_logs = text("""
            DELETE FROM service_logs
            WHERE created_at < NOW() - INTERVAL '30 days'
        """)
        result = conn.execute(delete_logs)
        print(f"Deleted {result.rowcount} old log entries")
        
        # Delete feature stats older than 90 days
        delete_stats = text("""
            DELETE FROM feature_stats
            WHERE calculated_at < NOW() - INTERVAL '90 days'
        """)
        result = conn.execute(delete_stats)
        print(f"Deleted {result.rowcount} old feature stats")
        
        conn.commit()


# Define DAG
with DAG(
    dag_id='feature_engineering_etl',
    default_args=default_args,
    description='ETL pipeline for feature engineering and metrics calculation',
    schedule_interval='0 2 * * *',  # Run at 2 AM daily
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=['mlops', 'etl', 'features'],
) as dag:
    
    start = EmptyOperator(task_id='start')
    
    calculate_stats_task = PythonOperator(
        task_id='calculate_feature_stats',
        python_callable=calculate_feature_stats,
    )
    
    calculate_metrics_task = PythonOperator(
        task_id='calculate_daily_metrics',
        python_callable=calculate_daily_metrics,
    )
    
    cleanup_task = PythonOperator(
        task_id='cleanup_old_logs',
        python_callable=cleanup_old_logs,
    )
    
    end = EmptyOperator(task_id='end')
    
    # Define task dependencies
    start >> [calculate_stats_task, calculate_metrics_task] >> cleanup_task >> end
