"""
Airflow DAG for Business Metrics Calculation.

This DAG calculates and stores business-relevant metrics for monitoring.
"""
from datetime import datetime, timedelta
from sqlalchemy import create_engine, text

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.empty import EmptyOperator

DATABASE_URL = "postgresql://churn_user:churn_password@postgres:5432/churn_db"

default_args = {
    'owner': 'mlops',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}


def calculate_business_metrics(**context):
    """Calculate business metrics from predictions."""
    engine = create_engine(DATABASE_URL)
    
    with engine.connect() as conn:
        # Calculate metrics for different time windows
        time_windows = [
            ('1_hour', '1 hour'),
            ('24_hours', '24 hours'),
            ('7_days', '7 days'),
            ('30_days', '30 days')
        ]
        
        for window_name, interval in time_windows:
            query = text(f"""
                SELECT 
                    COUNT(*) as total_predictions,
                    COUNT(DISTINCT customer_id) as unique_customers,
                    AVG(churn_probability) as avg_churn_prob,
                    STDDEV(churn_probability) as std_churn_prob,
                    SUM(CASE WHEN risk_level = 'high' THEN 1 ELSE 0 END)::float / 
                        NULLIF(COUNT(*), 0) as high_risk_ratio,
                    SUM(CASE WHEN churn_prediction THEN 1 ELSE 0 END)::float / 
                        NULLIF(COUNT(*), 0) as predicted_churn_rate
                FROM predictions
                WHERE created_at > NOW() - INTERVAL '{interval}'
            """)
            
            result = conn.execute(query)
            row = result.fetchone()
            
            if row and row[0] > 0:
                metrics = [
                    (f'total_predictions_{window_name}', float(row[0])),
                    (f'unique_customers_{window_name}', float(row[1])),
                    (f'avg_churn_prob_{window_name}', float(row[2]) if row[2] else 0),
                    (f'std_churn_prob_{window_name}', float(row[3]) if row[3] else 0),
                    (f'high_risk_ratio_{window_name}', float(row[4]) if row[4] else 0),
                    (f'predicted_churn_rate_{window_name}', float(row[5]) if row[5] else 0)
                ]
                
                for metric_name, metric_value in metrics:
                    insert_query = text("""
                        INSERT INTO model_metrics (model_version, metric_name, metric_value)
                        VALUES ('business', :metric_name, :metric_value)
                    """)
                    conn.execute(insert_query, {
                        'metric_name': metric_name,
                        'metric_value': metric_value
                    })
                
                print(f"Calculated business metrics for {window_name}")
        
        conn.commit()


def calculate_source_metrics(**context):
    """Calculate metrics by prediction source."""
    engine = create_engine(DATABASE_URL)
    
    with engine.connect() as conn:
        query = text("""
            SELECT 
                source,
                COUNT(*) as count,
                AVG(churn_probability) as avg_prob
            FROM predictions
            WHERE created_at > NOW() - INTERVAL '24 hours'
            GROUP BY source
        """)
        
        result = conn.execute(query)
        rows = result.fetchall()
        
        for row in rows:
            source, count, avg_prob = row
            
            metrics = [
                (f'predictions_count_{source}', float(count)),
                (f'avg_prob_{source}', float(avg_prob) if avg_prob else 0)
            ]
            
            for metric_name, metric_value in metrics:
                insert_query = text("""
                    INSERT INTO model_metrics (model_version, metric_name, metric_value)
                    VALUES ('source_metrics', :metric_name, :metric_value)
                """)
                conn.execute(insert_query, {
                    'metric_name': metric_name,
                    'metric_value': metric_value
                })
        
        conn.commit()
        print(f"Calculated source metrics for {len(rows)} sources")


def calculate_latency_metrics(**context):
    """Calculate latency metrics from service logs."""
    engine = create_engine(DATABASE_URL)
    
    with engine.connect() as conn:
        query = text("""
            SELECT 
                endpoint,
                AVG(latency_ms) as avg_latency,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY latency_ms) as p50_latency,
                PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms) as p95_latency,
                PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY latency_ms) as p99_latency,
                COUNT(*) as request_count
            FROM service_logs
            WHERE latency_ms IS NOT NULL
            AND created_at > NOW() - INTERVAL '1 hour'
            GROUP BY endpoint
        """)
        
        result = conn.execute(query)
        rows = result.fetchall()
        
        for row in rows:
            endpoint = row[0].replace('/', '_').strip('_') if row[0] else 'unknown'
            
            metrics = [
                (f'avg_latency_{endpoint}', float(row[1]) if row[1] else 0),
                (f'p50_latency_{endpoint}', float(row[2]) if row[2] else 0),
                (f'p95_latency_{endpoint}', float(row[3]) if row[3] else 0),
                (f'p99_latency_{endpoint}', float(row[4]) if row[4] else 0),
                (f'request_count_{endpoint}', float(row[5]) if row[5] else 0)
            ]
            
            for metric_name, metric_value in metrics:
                insert_query = text("""
                    INSERT INTO model_metrics (model_version, metric_name, metric_value)
                    VALUES ('latency', :metric_name, :metric_value)
                """)
                conn.execute(insert_query, {
                    'metric_name': metric_name,
                    'metric_value': metric_value
                })
        
        conn.commit()
        print(f"Calculated latency metrics for {len(rows)} endpoints")


# Define DAG
with DAG(
    dag_id='business_metrics_calculation',
    default_args=default_args,
    description='Calculate business and operational metrics',
    schedule_interval='*/15 * * * *',  # Run every 15 minutes
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=['mlops', 'metrics', 'business'],
) as dag:
    
    start = EmptyOperator(task_id='start')
    
    business_metrics = PythonOperator(
        task_id='calculate_business_metrics',
        python_callable=calculate_business_metrics,
    )
    
    source_metrics = PythonOperator(
        task_id='calculate_source_metrics',
        python_callable=calculate_source_metrics,
    )
    
    latency_metrics = PythonOperator(
        task_id='calculate_latency_metrics',
        python_callable=calculate_latency_metrics,
    )
    
    end = EmptyOperator(task_id='end')
    
    # Run all metrics calculations in parallel
    start >> [business_metrics, source_metrics, latency_metrics] >> end
