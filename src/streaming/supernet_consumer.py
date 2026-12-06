"""
SuperNet Consensus Streaming Worker
Subscribes to branch prediction events, accumulates patient lymph node series,
evaluates real-time Shannon Entropy Certainty Weights, and emits live consensus stages.
"""

import math
import time
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

from src.streaming.kafka_config import KafkaStreamConfig, get_consumer, get_producer

logger = logging.getLogger("SuperNetConsumer")


class SuperNetStreamingAggregator:
    STAGES = ["pN0", "pN0(i+)", "pN1mi", "pN1", "pN2"]

    def __init__(self, project_root: Optional[Path] = None, force_mock: bool = False):
        self.project_root = project_root or Path(__file__).resolve().parent.parent.parent
        self.consumer = get_consumer(
            KafkaStreamConfig.TOPIC_BRANCH_PREDICTIONS,
            group_id=KafkaStreamConfig.GROUP_SUPERNET_AGGREGATOR,
            force_mock=force_mock,
            consumer_timeout_ms=1000,
        )
        self.producer = get_producer(force_mock=force_mock)

        # In-memory patient accumulation buffer
        # patient_id -> {"nodes": set(), "last_branches": dict, "consensus": dict}
        self.patient_buffers: Dict[str, Dict[str, Any]] = {}
        self.live_events_log: List[Dict[str, Any]] = []
        self.live_output_path = self.project_root / "output" / "final_fusion_predictions" / "streaming_live_consensus.json"
        self.live_output_path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def calculate_entropy(probs: List[float], eps: float = 1e-7) -> float:
        """Calculates Shannon entropy: H(P) = -sum(p * log2(p + eps))"""
        return float(-sum(p * math.log2(p + eps) for p in probs if p > 0))

    def compute_entropy_consensus(
        self,
        b1_probs: List[float],
        b2_probs: List[float],
        b3_probs: List[float],
        delta: float = 0.05,
    ) -> Dict[str, Any]:
        """
        Calculates dynamic Shannon entropy certainty weights and consensus posterior.
        """
        max_h = math.log2(len(self.STAGES))  # ~2.3219 bits
        h1 = self.calculate_entropy(b1_probs)
        h2 = self.calculate_entropy(b2_probs)
        h3 = self.calculate_entropy(b3_probs)

        # Certainty scores
        s1 = max(0.0, max_h - h1) + delta
        s2 = max(0.0, max_h - h2) + delta
        s3 = max(0.0, max_h - h3) + delta
        total_s = s1 + s2 + s3

        w1 = s1 / total_s
        w2 = s2 / total_s
        w3 = s3 / total_s

        consensus_probs = [
            float(w1 * b1_probs[i] + w2 * b2_probs[i] + w3 * b3_probs[i])
            for i in range(len(self.STAGES))
        ]
        total_p = sum(consensus_probs)
        consensus_probs = [round(p / total_p, 4) for p in consensus_probs]

        best_idx = int(max(range(len(consensus_probs)), key=lambda i: consensus_probs[i]))
        predicted_stage = self.STAGES[best_idx]
        confidence = float(consensus_probs[best_idx])

        return {
            "predicted_stage": predicted_stage,
            "confidence": confidence,
            "consensus_probabilities": consensus_probs,
            "entropy_weights": {
                "branch1": round(w1, 4),
                "branch2": round(w2, 4),
                "branch3": round(w3, 4),
            },
            "branch_entropies": {
                "branch1": round(h1, 4),
                "branch2": round(h2, 4),
                "branch3": round(h3, 4),
            },
        }

    def process_branch_event(self, event_value: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        patient_id = event_value.get("patient_id")
        slide_id = event_value.get("slide_id")
        node_idx = event_value.get("node_idx", 0)
        total_nodes = event_value.get("total_nodes", 5)
        branches = event_value.get("branches", {})

        if not patient_id or not branches:
            return None

        if patient_id not in self.patient_buffers:
            self.patient_buffers[patient_id] = {
                "nodes_processed": set(),
                "slides": [],
                "latest_branches": {},
            }

        buf = self.patient_buffers[patient_id]
        buf["nodes_processed"].add(node_idx)
        buf["slides"].append(slide_id)
        buf["latest_branches"] = branches

        b1_probs = branches["branch1"]["probabilities"]
        b2_probs = branches["branch2"]["probabilities"]
        b3_probs = branches["branch3"]["probabilities"]

        consensus_result = self.compute_entropy_consensus(b1_probs, b2_probs, b3_probs)
        nodes_count = len(buf["nodes_processed"])
        is_complete = (nodes_count >= total_nodes)

        consensus_event = {
            "event_type": "SUPERNET_CONSENSUS_UPDATED",
            "patient_id": patient_id,
            "slide_id": slide_id,
            "nodes_received": nodes_count,
            "total_nodes": total_nodes,
            "progress_percent": round((nodes_count / total_nodes) * 100, 1),
            "is_complete": is_complete,
            "consensus_stage": consensus_result["predicted_stage"],
            "confidence": consensus_result["confidence"],
            "entropy_weights": consensus_result["entropy_weights"],
            "branch_entropies": consensus_result["branch_entropies"],
            "consensus_probabilities": consensus_result["consensus_probabilities"],
            "branch_stages": {
                "branch1": branches["branch1"]["predicted_stage"],
                "branch2": branches["branch2"]["predicted_stage"],
                "branch3": branches["branch3"]["predicted_stage"],
            },
            "timestamp": time.time(),
        }

        # Save to buffer and live log
        buf["consensus"] = consensus_event
        self.live_events_log.append(consensus_event)
        self._persist_live_state()

        # Emit to Kafka
        self.producer.send(KafkaStreamConfig.TOPIC_SUPERNET_CONSENSUS, consensus_event)
        self.producer.flush()

        logger.info(
            "[SuperNet Streaming Aggregator] Patient %s (%d/%d nodes): Consensus=%s (Conf: %.4f) [Weights: B1=%.2f, B2=%.2f, B3=%.2f]",
            patient_id, nodes_count, total_nodes,
            consensus_result["predicted_stage"], consensus_result["confidence"],
            consensus_result["entropy_weights"]["branch1"],
            consensus_result["entropy_weights"]["branch2"],
            consensus_result["entropy_weights"]["branch3"],
        )
        return consensus_event

    def _persist_live_state(self):
        """Writes current live patient states to disk for Streamlit dashboard ingestion (merging with existing state)."""
        try:
            existing_patients = {}
            existing_events = []
            if self.live_output_path.exists():
                try:
                    with open(self.live_output_path, "r") as f:
                        prev = json.load(f)
                        existing_patients = prev.get("patients", {})
                        existing_events = prev.get("recent_events", [])
                except Exception:
                    pass

            for pid, pdata in self.patient_buffers.items():
                if "consensus" in pdata:
                    existing_patients[pid] = pdata["consensus"]

            combined_events = (existing_events + self.live_events_log)[-20:]
            state = {
                "timestamp": time.time(),
                "patients": existing_patients,
                "recent_events": combined_events,
            }
            with open(self.live_output_path, "w") as f:
                json.dump(state, f, indent=2)
        except Exception as e:
            logger.warning("Could not persist live streaming state: %s", e)

    def poll_and_process(self, max_records: int = 10, timeout_ms: int = 500) -> int:
        count = 0
        records_dict = self.consumer.poll(timeout_ms=timeout_ms, max_records=max_records)
        for _, records in records_dict.items():
            for rec in records:
                self.process_branch_event(rec.value)
                count += 1
        return count

    def close(self):
        self.consumer.close()
        self.producer.close()
