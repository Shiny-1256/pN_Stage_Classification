"""
Streaming Package for Real-Time Kafka Data Ingestion and Inference
"""
from src.streaming.kafka_config import KafkaStreamConfig, get_producer, get_consumer

__all__ = ["KafkaStreamConfig", "get_producer", "get_consumer"]
