"""
Kafka Consumer for async churn predictions.
"""
import os
import json
import uuid
import logging
import time
from datetime import datetime

from kafka import KafkaConsumer, KafkaProducer
from kafka.errors import KafkaError
from sqlalchemy import create_engine, Column, String, Float, Boolean, DateTime, Integer, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

from model_loader import ChurnModelLoader

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='{"time": "%(asctime)s", "level": "%(levelname)s", "message": "%(message)s"}'
)
logger = logging.getLogger(__name__)

# Configuration
KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
PREDICTION_REQUEST_TOPIC = "churn_prediction_requests"
PREDICTION_RESULT_TOPIC = "churn_prediction_results"
CONSUMER_GROUP = "churn_prediction_consumers"

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://churn_user:churn_password@postgres:5432/churn_db"
)

# Database setup
engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class Prediction(Base):
    """Prediction record."""
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    prediction_id = Column(String(50), unique=True, nullable=False, index=True)
    customer_id = Column(String(50), nullable=False, index=True)
    churn_probability = Column(Float, nullable=False)
    churn_prediction = Column(Boolean, nullable=False)
    risk_level = Column(String(20), nullable=False)
    model_version = Column(String(20), nullable=False)
    features_json = Column(Text, nullable=True)
    source = Column(String(20), default="kafka")
    created_at = Column(DateTime, default=datetime.utcnow, index=True)


def wait_for_kafka(max_retries=30, delay=2):
    """Wait for Kafka to be available."""
    for i in range(max_retries):
        try:
            consumer = KafkaConsumer(
                bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
                consumer_timeout_ms=1000
            )
            consumer.close()
            logger.info("Kafka is available")
            return True
        except Exception as e:
            logger.info(f"Waiting for Kafka... ({i+1}/{max_retries})")
            time.sleep(delay)
    
    logger.error("Kafka not available after max retries")
    return False


def wait_for_database(max_retries=30, delay=2):
    """Wait for database to be available."""
    for i in range(max_retries):
        try:
            with engine.connect() as conn:
                conn.execute("SELECT 1")
            logger.info("Database is available")
            return True
        except Exception:
            logger.info(f"Waiting for database... ({i+1}/{max_retries})")
            time.sleep(delay)
    
    logger.error("Database not available after max retries")
    return False


def save_prediction(
    prediction_id: str,
    customer_id: str,
    probability: float,
    prediction: bool,
    risk_level: str,
    model_version: str,
    features: dict
):
    """Save prediction to database."""
    db = SessionLocal()
    try:
        pred_record = Prediction(
            prediction_id=prediction_id,
            customer_id=customer_id,
            churn_probability=probability,
            churn_prediction=prediction,
            risk_level=risk_level,
            model_version=model_version,
            features_json=json.dumps(features),
            source="kafka"
        )
        db.add(pred_record)
        db.commit()
        logger.info(f"Saved prediction {prediction_id} to database")
    except Exception as e:
        logger.error(f"Failed to save prediction: {e}")
        db.rollback()
    finally:
        db.close()


def main():
    """Main consumer loop."""
    logger.info("Starting Kafka Consumer for Churn Predictions...")
    
    # Wait for dependencies
    if not wait_for_database():
        return
    if not wait_for_kafka():
        return
    
    # Load model
    try:
        model = ChurnModelLoader()
        logger.info(f"Model loaded: version {model.version}")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return
    
    # Create Kafka consumer
    consumer = KafkaConsumer(
        PREDICTION_REQUEST_TOPIC,
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        group_id=CONSUMER_GROUP,
        value_deserializer=lambda m: json.loads(m.decode('utf-8')),
        auto_offset_reset='earliest',
        enable_auto_commit=True,
        max_poll_interval_ms=300000
    )
    
    # Create Kafka producer for results
    producer = KafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        value_serializer=lambda v: json.dumps(v).encode('utf-8')
    )
    
    logger.info(f"Consuming from topic: {PREDICTION_REQUEST_TOPIC}")
    
    try:
        for message in consumer:
            try:
                data = message.value
                request_id = data.get("request_id", f"kafka_{uuid.uuid4().hex[:12]}")
                customer_data = data.get("data", {}).get("customer", {})
                
                logger.info(f"Processing request: {request_id}")
                
                # Make prediction
                probability, prediction, risk_level = model.predict(customer_data)
                
                prediction_id = f"pred_{uuid.uuid4().hex[:12]}"
                customer_id = customer_data.get("customer_id", "unknown")
                
                # Save to database
                save_prediction(
                    prediction_id=prediction_id,
                    customer_id=customer_id,
                    probability=probability,
                    prediction=prediction,
                    risk_level=risk_level,
                    model_version=model.version,
                    features=customer_data
                )
                
                # Send result to Kafka
                result = {
                    "request_id": request_id,
                    "prediction_id": prediction_id,
                    "customer_id": customer_id,
                    "churn_probability": probability,
                    "churn_prediction": prediction,
                    "risk_level": risk_level,
                    "model_version": model.version,
                    "timestamp": datetime.utcnow().isoformat()
                }
                
                producer.send(PREDICTION_RESULT_TOPIC, value=result)
                producer.flush()
                
                logger.info(f"Processed request {request_id}: prob={probability:.3f}, risk={risk_level}")
                
            except Exception as e:
                logger.error(f"Error processing message: {e}")
                
    except KeyboardInterrupt:
        logger.info("Shutting down consumer...")
    finally:
        consumer.close()
        producer.close()


if __name__ == "__main__":
    main()
