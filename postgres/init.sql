-- Initialize Churn Prediction Database Schema

-- Enable UUID extension
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Create predictions table
CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL PRIMARY KEY,
    prediction_id VARCHAR(50) UNIQUE NOT NULL,
    customer_id VARCHAR(50) NOT NULL,
    churn_probability FLOAT NOT NULL,
    churn_prediction BOOLEAN NOT NULL,
    risk_level VARCHAR(20) NOT NULL,
    model_version VARCHAR(20) NOT NULL,
    features_json TEXT,
    source VARCHAR(20) DEFAULT 'api',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create indexes for predictions
CREATE INDEX IF NOT EXISTS idx_predictions_customer_id ON predictions(customer_id);
CREATE INDEX IF NOT EXISTS idx_predictions_risk_level ON predictions(risk_level);
CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions(created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_source ON predictions(source);

-- Create model_metrics table
CREATE TABLE IF NOT EXISTS model_metrics (
    id SERIAL PRIMARY KEY,
    model_version VARCHAR(20) NOT NULL,
    metric_name VARCHAR(50) NOT NULL,
    metric_value FLOAT NOT NULL,
    calculated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_model_metrics_version ON model_metrics(model_version);
CREATE INDEX IF NOT EXISTS idx_model_metrics_calculated_at ON model_metrics(calculated_at);

-- Create feature_stats table for monitoring
CREATE TABLE IF NOT EXISTS feature_stats (
    id SERIAL PRIMARY KEY,
    feature_name VARCHAR(100) NOT NULL,
    mean_value FLOAT,
    std_value FLOAT,
    min_value FLOAT,
    max_value FLOAT,
    missing_count INTEGER DEFAULT 0,
    calculated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_feature_stats_name ON feature_stats(feature_name);

-- Create service_logs table
CREATE TABLE IF NOT EXISTS service_logs (
    id SERIAL PRIMARY KEY,
    level VARCHAR(20) NOT NULL,
    message TEXT NOT NULL,
    endpoint VARCHAR(100),
    latency_ms FLOAT,
    status_code INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_service_logs_created_at ON service_logs(created_at);
CREATE INDEX IF NOT EXISTS idx_service_logs_level ON service_logs(level);

-- Create customers table for feature store
CREATE TABLE IF NOT EXISTS customers (
    id SERIAL PRIMARY KEY,
    customer_id VARCHAR(50) UNIQUE NOT NULL,
    gender VARCHAR(10),
    senior_citizen INTEGER,
    partner VARCHAR(5),
    dependents VARCHAR(5),
    tenure INTEGER,
    phone_service VARCHAR(5),
    multiple_lines VARCHAR(30),
    internet_service VARCHAR(20),
    online_security VARCHAR(30),
    online_backup VARCHAR(30),
    device_protection VARCHAR(30),
    tech_support VARCHAR(30),
    streaming_tv VARCHAR(30),
    streaming_movies VARCHAR(30),
    contract VARCHAR(20),
    paperless_billing VARCHAR(5),
    payment_method VARCHAR(40),
    monthly_charges FLOAT,
    total_charges FLOAT,
    churn VARCHAR(5),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_customers_customer_id ON customers(customer_id);

-- Create daily_metrics view
CREATE OR REPLACE VIEW daily_metrics AS
SELECT 
    DATE(created_at) as date,
    COUNT(*) as total_predictions,
    AVG(churn_probability) as avg_probability,
    SUM(CASE WHEN risk_level = 'high' THEN 1 ELSE 0 END) as high_risk_count,
    SUM(CASE WHEN risk_level = 'medium' THEN 1 ELSE 0 END) as medium_risk_count,
    SUM(CASE WHEN risk_level = 'low' THEN 1 ELSE 0 END) as low_risk_count,
    SUM(CASE WHEN churn_prediction THEN 1 ELSE 0 END) as churn_predicted_count
FROM predictions
GROUP BY DATE(created_at)
ORDER BY date DESC;

-- Create hourly_metrics view for monitoring
CREATE OR REPLACE VIEW hourly_metrics AS
SELECT 
    DATE_TRUNC('hour', created_at) as hour,
    COUNT(*) as total_predictions,
    AVG(churn_probability) as avg_probability,
    source,
    model_version
FROM predictions
WHERE created_at > NOW() - INTERVAL '24 hours'
GROUP BY DATE_TRUNC('hour', created_at), source, model_version
ORDER BY hour DESC;

-- Grant permissions
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO churn_user;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO churn_user;

-- Insert sample data for demo
INSERT INTO predictions (prediction_id, customer_id, churn_probability, churn_prediction, risk_level, model_version, source)
VALUES 
    ('pred_demo001', 'CUST-001', 0.15, false, 'low', '1.0.0', 'api'),
    ('pred_demo002', 'CUST-002', 0.45, false, 'medium', '1.0.0', 'api'),
    ('pred_demo003', 'CUST-003', 0.82, true, 'high', '1.0.0', 'api'),
    ('pred_demo004', 'CUST-004', 0.23, false, 'low', '1.0.0', 'kafka'),
    ('pred_demo005', 'CUST-005', 0.67, true, 'medium', '1.0.0', 'kafka')
ON CONFLICT (prediction_id) DO NOTHING;

-- Insert sample model metrics
INSERT INTO model_metrics (model_version, metric_name, metric_value)
VALUES 
    ('1.0.0', 'roc_auc', 0.84),
    ('1.0.0', 'pr_auc', 0.65),
    ('1.0.0', 'precision', 0.72),
    ('1.0.0', 'recall', 0.68),
    ('1.0.0', 'f1_score', 0.70);

COMMENT ON TABLE predictions IS 'Stores all churn predictions made by the ML service';
COMMENT ON TABLE model_metrics IS 'Stores model performance metrics for monitoring';
COMMENT ON TABLE feature_stats IS 'Stores feature statistics for data drift detection';
COMMENT ON TABLE service_logs IS 'Stores service logs for debugging and monitoring';
COMMENT ON TABLE customers IS 'Feature store for customer data';
