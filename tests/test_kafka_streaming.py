"""
Unit & Integration Tests for Real-Time Kafka Streaming Module
"""

import math
import unittest
from pathlib import Path

from src.streaming.kafka_config import (
    KafkaStreamConfig,
    MockKafkaBroker,
    MockProducer,
    MockConsumer,
    is_kafka_available,
)
from src.streaming.slide_producer import SlideIngestionProducer
from src.streaming.branch_consumer import BranchInferenceConsumer
from src.streaming.supernet_consumer import SuperNetStreamingAggregator


class TestKafkaStreamingModule(unittest.TestCase):
    def setUp(self):
        MockKafkaBroker().reset()

    def test_kafka_stream_config(self):
        topics = KafkaStreamConfig.all_topics()
        self.assertIn("wsi-slide-events", topics)
        self.assertIn("branch-inference-jobs", topics)
        self.assertIn("branch-predictions", topics)
        self.assertIn("supernet-consensus-events", topics)
        self.assertEqual(len(topics), 4)

    def test_mock_broker_pubsub(self):
        broker = MockKafkaBroker()
        producer = MockProducer()
        consumer = MockConsumer("test-topic", consumer_timeout_ms=500)

        payload = {"message": "hello", "val": 42}
        producer.send("test-topic", payload)

        records = consumer.poll(timeout_ms=300, max_records=1)
        self.assertIn("mock_topic", records)
        self.assertEqual(len(records["mock_topic"]), 1)
        self.assertEqual(records["mock_topic"][0].value["val"], 42)

    def test_slide_producer_event_generation(self):
        producer = SlideIngestionProducer(force_mock=True)
        evt = producer.publish_slide_event(
            slide_id="patient_000_node_0",
            patient_id="patient_000",
            node_idx=0,
        )
        self.assertEqual(evt["event_type"], "SLIDE_SCANNED")
        self.assertEqual(evt["patient_id"], "patient_000")
        self.assertEqual(evt["node_idx"], 0)
        self.assertEqual(evt["total_nodes"], 5)
        producer.close()

    def test_branch_inference_consumer(self):
        consumer = BranchInferenceConsumer(force_mock=True)
        record = {
            "job_type": "SLIDE_INFERENCE",
            "patient_id": "patient_000",
            "slide_id": "patient_000_node_0",
            "node_idx": 0,
            "total_nodes": 5,
        }
        res = consumer.process_one_record(record)
        self.assertIsNotNone(res)
        self.assertEqual(res["event_type"], "BRANCHES_EVALUATED")
        self.assertIn("branch1", res["branches"])
        self.assertIn("branch2", res["branches"])
        self.assertIn("branch3", res["branches"])
        self.assertEqual(len(res["branches"]["branch1"]["probabilities"]), 5)
        consumer.close()

    def test_supernet_entropy_calculation(self):
        aggregator = SuperNetStreamingAggregator(force_mock=True)

        # High certainty distribution: entropy should be small
        sharp_probs = [0.96, 0.01, 0.01, 0.01, 0.01]
        h_sharp = aggregator.calculate_entropy(sharp_probs)
        self.assertLess(h_sharp, 0.5)

        # Uniform distribution: entropy should be close to log2(5) ~= 2.3219
        uniform_probs = [0.2, 0.2, 0.2, 0.2, 0.2]
        h_uniform = aggregator.calculate_entropy(uniform_probs)
        self.assertAlmostEqual(h_uniform, math.log2(5), places=2)

        # Consensus weighting test
        b1 = [0.90, 0.05, 0.03, 0.01, 0.01]  # decisive pN0
        b2 = [0.20, 0.20, 0.20, 0.20, 0.20]  # uncertain
        b3 = [0.85, 0.08, 0.04, 0.02, 0.01]  # decisive pN0

        consensus = aggregator.compute_entropy_consensus(b1, b2, b3)
        self.assertEqual(consensus["predicted_stage"], "pN0")
        # b2 weight should be significantly lower than b1 and b3
        self.assertLess(consensus["entropy_weights"]["branch2"], consensus["entropy_weights"]["branch1"])
        self.assertLess(consensus["entropy_weights"]["branch2"], consensus["entropy_weights"]["branch3"])
        aggregator.close()

    def test_end_to_end_streaming_pipeline(self):
        MockKafkaBroker().reset()
        producer = SlideIngestionProducer(force_mock=True)
        branch_worker = BranchInferenceConsumer(force_mock=True)
        supernet_aggregator = SuperNetStreamingAggregator(force_mock=True)

        # Stream all 5 slides of patient_015
        slides = producer.get_patient_slides("patient_015")
        for idx, sid in enumerate(slides):
            # 1. Produce
            producer.publish_slide_event(sid, "patient_015", idx)
            # 2. Consume job & evaluate branches
            branch_worker.poll_and_process(max_records=5, timeout_ms=300)
            # 3. SuperNet aggregate
            supernet_aggregator.poll_and_process(max_records=5, timeout_ms=300)

        buf = supernet_aggregator.patient_buffers.get("patient_015", {})
        self.assertIn("consensus", buf)
        consensus = buf["consensus"]
        self.assertEqual(consensus["nodes_received"], 5)
        self.assertTrue(consensus["is_complete"])
        self.assertEqual(consensus["consensus_stage"], "pN1")

        producer.close()
        branch_worker.close()
        supernet_aggregator.close()


if __name__ == "__main__":
    unittest.main()
