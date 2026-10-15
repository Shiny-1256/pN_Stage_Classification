"""
Unified Real-Time Data Streaming CLI Runner
Orchestrates Kafka Producer, Branch Inference Consumer, and SuperNet Consensus Aggregator.
"""

import sys
import time
import argparse
import logging
import threading
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.streaming.kafka_config import KafkaStreamConfig, is_kafka_available
from src.streaming.slide_producer import SlideIngestionProducer
from src.streaming.branch_consumer import BranchInferenceConsumer
from src.streaming.supernet_consumer import SuperNetStreamingAggregator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("StreamingPipelineRunner")


def run_pipeline(
    patient_id: str = "patient_000",
    interval: float = 1.0,
    force_mock: bool = False,
):
    print("=" * 80)
    print("      REAL-TIME AI-ASSISTED pN STAGE STREAMING PIPELINE (KAFKA)")
    print("=" * 80)

    kafka_online = is_kafka_available()
    if kafka_online and not force_mock:
        print(f"[Broker Status] Apache Kafka broker ONLINE at {KafkaStreamConfig.BOOTSTRAP_SERVERS}")
        print(f"[Kafka-UI] Web Monitor active at http://localhost:8080")
    else:
        print("[Broker Status] Real-Time In-Memory PubSub Fallback Active (Kafka broker offline or force_mock=True)")

    print(f"[Streaming Target] Patient: {patient_id} | Stream Interval: {interval}s")
    print("-" * 80)

    # Initialize components
    producer = SlideIngestionProducer(project_root=PROJECT_ROOT, force_mock=force_mock)
    branch_worker = BranchInferenceConsumer(project_root=PROJECT_ROOT, force_mock=force_mock)
    supernet_worker = SuperNetStreamingAggregator(project_root=PROJECT_ROOT, force_mock=force_mock)

    stop_event = threading.Event()

    def branch_consumer_loop():
        while not stop_event.is_set():
            branch_worker.poll_and_process(max_records=5, timeout_ms=300)
            time.sleep(0.05)

    def supernet_consumer_loop():
        while not stop_event.is_set():
            supernet_worker.poll_and_process(max_records=5, timeout_ms=300)
            time.sleep(0.05)

    # Start consumer threads
    t_branch = threading.Thread(target=branch_consumer_loop, daemon=True)
    t_supernet = threading.Thread(target=supernet_consumer_loop, daemon=True)
    t_branch.start()
    t_supernet.start()

    time.sleep(0.5)

    # Stream the slides
    target_patients = (
        ["patient_000", "patient_001", "patient_004", "patient_015"]
        if patient_id.lower() == "all"
        else [patient_id]
    )

    for pid in target_patients:
        print(f"\n>>> [Producer] Starting stream for {pid}...")
        producer.stream_patient(patient_id=pid, interval=interval)
        # Give consumers time to drain
        time.sleep(1.0)

    print("\n>>> Waiting for streaming pipeline to finish processing all events...")
    time.sleep(2.0)
    stop_event.set()

    t_branch.join(timeout=2.0)
    t_supernet.join(timeout=2.0)

    producer.close()
    branch_worker.close()
    supernet_worker.close()

    print("\n" + "=" * 80)
    print("                    STREAMING PIPELINE EXECUTION SUMMARY")
    print("=" * 80)
    for pid in target_patients:
        buf = supernet_worker.patient_buffers.get(pid, {})
        consensus = buf.get("consensus", {})
        if consensus:
            print(f"Patient: {pid}")
            print(f"  Nodes Processed:      {consensus.get('nodes_received')}/5")
            print(f"  Consensus pN-Stage:   {consensus.get('consensus_stage')}")
            print(f"  Consensus Confidence: {consensus.get('confidence'):.4f}")
            print(f"  Entropy Weights:      {consensus.get('entropy_weights')}")
            print(f"  Branch Stages:        {consensus.get('branch_stages')}")
            print("-" * 50)
        else:
            print(f"Patient: {pid} (No consensus generated)")

    print(f"\nLive streaming state saved to: output/final_fusion_predictions/streaming_live_consensus.json")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Real-Time Kafka Streaming Runner for pN-Staging")
    parser.add_argument("--patient", type=str, default="patient_000", help="Patient ID to stream (or 'all')")
    parser.add_argument("--interval", type=float, default=0.5, help="Seconds between slide stream events")
    parser.add_argument("--force_mock", action="store_true", help="Force in-memory mock broker")
    args = parser.parse_args()

    run_pipeline(
        patient_id=args.patient,
        interval=args.interval,
        force_mock=args.force_mock,
    )


if __name__ == "__main__":
    main()
