"""
Kafka Configuration, Serialization, and Connection Manager
Provides unified Kafka Producer/Consumer factories with automatic fallback
to an in-memory PubSub broker when the Docker/Kafka daemon is offline.
"""

import os
import json
import time
import socket
import logging
from queue import Queue, Empty
from typing import Dict, Any, List, Optional, Callable

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("KafkaStreamConfig")


class KafkaStreamConfig:
    BOOTSTRAP_SERVERS: str = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")

    # Kafka Topic Definitions
    TOPIC_WSI_SLIDE_EVENTS: str = "wsi-slide-events"
    TOPIC_BRANCH_INFERENCE_JOBS: str = "branch-inference-jobs"
    TOPIC_BRANCH_PREDICTIONS: str = "branch-predictions"
    TOPIC_SUPERNET_CONSENSUS: str = "supernet-consensus-events"

    # Consumer Groups
    GROUP_BRANCH_WORKERS: str = "branch-inference-workers"
    GROUP_SUPERNET_AGGREGATOR: str = "supernet-consensus-aggregator"
    GROUP_DASHBOARD_MONITOR: str = "dashboard-realtime-monitor"

    @classmethod
    def all_topics(cls) -> List[str]:
        return [
            cls.TOPIC_WSI_SLIDE_EVENTS,
            cls.TOPIC_BRANCH_INFERENCE_JOBS,
            cls.TOPIC_BRANCH_PREDICTIONS,
            cls.TOPIC_SUPERNET_CONSENSUS,
        ]


def is_kafka_available(bootstrap_servers: str = None, timeout: float = 1.5) -> bool:
    """Checks if Kafka broker port is open and responding."""
    servers = bootstrap_servers or KafkaStreamConfig.BOOTSTRAP_SERVERS
    host_port = servers.split(",")[0].strip()
    if ":" in host_port:
        host, port_str = host_port.split(":")
        port = int(port_str)
    else:
        host, port = host_port, 9092

    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        result = sock.connect_ex((host, port))
        sock.close()
        return result == 0
    except Exception:
        return False


# In-Memory Broker Implementation for Local / Mock / Test Execution
class MockKafkaBroker:
    _instance = None
    _topics: Dict[str, List[Queue]] = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(MockKafkaBroker, cls).__new__(cls)
            cls._instance._topics = {}
        return cls._instance

    def register_consumer(self, topic: str) -> Queue:
        if topic not in self._topics:
            self._topics[topic] = []
        q = Queue()
        self._topics[topic].append(q)
        return q

    def publish(self, topic: str, message: Dict[str, Any]):
        if topic in self._topics:
            for q in self._topics[topic]:
                q.put(message)

    def reset(self):
        self._topics.clear()


class MockProducer:
    def __init__(self):
        self.broker = MockKafkaBroker()

    def send(self, topic: str, value: Dict[str, Any]):
        self.broker.publish(topic, value)
        class FutureResult:
            def get(self, timeout=None):
                return True
        return FutureResult()

    def flush(self):
        pass

    def close(self):
        pass


class MockConsumerRecord:
    def __init__(self, topic: str, value: Any, timestamp: float):
        self.topic = topic
        self.value = value
        self.timestamp = timestamp


class MockConsumer:
    def __init__(self, *topics: str, consumer_timeout_ms: int = 1000):
        self.broker = MockKafkaBroker()
        self.queues = [self.broker.register_consumer(t) for t in topics]
        self.consumer_timeout_ms = consumer_timeout_ms

    def __iter__(self):
        return self

    def __next__(self):
        timeout = self.consumer_timeout_ms / 1000.0
        start_time = time.time()
        while time.time() - start_time < timeout:
            for q in self.queues:
                try:
                    msg = q.get_nowait()
                    return MockConsumerRecord("mock_topic", msg, time.time())
                except Empty:
                    continue
            time.sleep(0.05)
        raise StopIteration

    def poll(self, timeout_ms: int = 500, max_records: int = 10) -> Dict[str, List[MockConsumerRecord]]:
        records = []
        timeout = timeout_ms / 1000.0
        start_time = time.time()
        while len(records) < max_records and (time.time() - start_time < timeout):
            for q in self.queues:
                try:
                    msg = q.get_nowait()
                    records.append(MockConsumerRecord("mock_topic", msg, time.time()))
                except Empty:
                    continue
            if not records:
                time.sleep(0.02)
        return {"mock_topic": records} if records else {}

    def close(self):
        pass


def get_producer(force_mock: bool = False):
    """
    Returns a KafkaProducer instance if Kafka is reachable,
    otherwise returns a thread-safe MockProducer.
    """
    if not force_mock and is_kafka_available():
        try:
            from kafka import KafkaProducer
            producer = KafkaProducer(
                bootstrap_servers=KafkaStreamConfig.BOOTSTRAP_SERVERS,
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                retries=3,
                request_timeout_ms=5000,
            )
            logger.info("Connected to live Apache Kafka broker at %s", KafkaStreamConfig.BOOTSTRAP_SERVERS)
            return producer
        except Exception as e:
            logger.warning("KafkaProducer initialization failed (%s). Falling back to MockProducer.", e)

    logger.info("Using In-Memory MockProducer (Kafka broker offline or force_mock=True)")
    return MockProducer()


def get_consumer(*topics: str, group_id: str = None, force_mock: bool = False, consumer_timeout_ms: int = 1000):
    """
    Returns a KafkaConsumer instance if Kafka is reachable,
    otherwise returns a MockConsumer.
    """
    if not force_mock and is_kafka_available():
        try:
            from kafka import KafkaConsumer
            consumer = KafkaConsumer(
                *topics,
                bootstrap_servers=KafkaStreamConfig.BOOTSTRAP_SERVERS,
                group_id=group_id,
                value_deserializer=lambda m: json.loads(m.decode("utf-8")),
                auto_offset_reset="latest",
                enable_auto_commit=True,
                consumer_timeout_ms=consumer_timeout_ms,
            )
            logger.info("Connected KafkaConsumer subscribed to %s (group: %s)", topics, group_id)
            return consumer
        except Exception as e:
            logger.warning("KafkaConsumer initialization failed (%s). Falling back to MockConsumer.", e)

    logger.info("Using In-Memory MockConsumer for topics %s", topics)
    return MockConsumer(*topics, consumer_timeout_ms=consumer_timeout_ms)
