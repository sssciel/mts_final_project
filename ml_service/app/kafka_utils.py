"""
Kafka producer and consumer utilities.
"""
import os
import json
import logging
from typing import Optional, Dict, Any
from kafka import KafkaProducer, KafkaConsumer
from kafka.errors import KafkaError

logger = logging.getLogger(__name__)

# Kafka configuration
KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
PREDICTION_REQUEST_TOPIC = "churn_prediction_requests"
PREDICTION_RESULT_TOPIC = "churn_prediction_results"


class KafkaService:
    """Kafka producer service for async predictions."""

    def __init__(self):
        self.producer: Optional[KafkaProducer] = None
        self._connect()

    def _connect(self):
        """Connect to Kafka broker."""
        try:
            self.producer = KafkaProducer(
                bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
                value_serializer=lambda v: json.dumps(v).encode('utf-8'),
                key_serializer=lambda k: k.encode('utf-8') if k else None,
                acks='all',
                retries=3,
                max_block_ms=5000
            )
            logger.info(f"Connected to Kafka at {KAFKA_BOOTSTRAP_SERVERS}")
        except KafkaError as e:
            logger.error(f"Failed to connect to Kafka: {e}")
            self.producer = None

    def send_prediction_request(self, request_id: str, data: Dict[str, Any]) -> bool:
        """Send prediction request to Kafka."""
        if not self.producer:
            logger.warning("Kafka producer not available")
            return False

        try:
            message = {
                "request_id": request_id,
                "data": data,
                "timestamp": data.get("timestamp")
            }
            future = self.producer.send(
                PREDICTION_REQUEST_TOPIC,
                key=request_id,
                value=message
            )
            future.get(timeout=10)
            logger.info(f"Sent prediction request {request_id} to Kafka")
            return True
        except KafkaError as e:
            logger.error(f"Failed to send message to Kafka: {e}")
            return False

    def send_prediction_result(self, request_id: str, result: Dict[str, Any]) -> bool:
        """Send prediction result to Kafka."""
        if not self.producer:
            return False

        try:
            future = self.producer.send(
                PREDICTION_RESULT_TOPIC,
                key=request_id,
                value=result
            )
            future.get(timeout=10)
            return True
        except KafkaError as e:
            logger.error(f"Failed to send result to Kafka: {e}")
            return False

    def is_connected(self) -> bool:
        """Check if Kafka is connected."""
        if not self.producer:
            return False
        try:
            self.producer.partitions_for(PREDICTION_REQUEST_TOPIC)
            return True
        except Exception:
            return False

    def close(self):
        """Close Kafka producer."""
        if self.producer:
            self.producer.close()


# Global Kafka service instance
kafka_service = KafkaService()
