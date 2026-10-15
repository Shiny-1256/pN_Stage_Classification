"""
WSI Slide Ingestion Producer
Simulates scanner digitization events and publishes slide jobs to Kafka.
"""

import time
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

from src.streaming.kafka_config import KafkaStreamConfig, get_producer

logger = logging.getLogger("SlideProducer")


class SlideIngestionProducer:
    def __init__(self, project_root: Optional[Path] = None, force_mock: bool = False):
        self.project_root = project_root or Path(__file__).resolve().parent.parent.parent
        self.producer = get_producer(force_mock=force_mock)
        self.slide_meta_path = self.project_root / "output" / "slide_visualizations" / "slide_meta.json"
        self.summary_csv_path = self.project_root / "output" / "branch3_multimodal" / "slides_multimodal_summary.csv"
        self._slide_cache = self._load_slide_manifest()

    def _load_slide_manifest(self) -> Dict[str, Dict[str, Any]]:
        manifest = {}
        if self.slide_meta_path.exists():
            try:
                with open(self.slide_meta_path, "r") as f:
                    meta = json.load(f)
                    for sid, sdata in meta.items():
                        manifest[sid] = sdata
            except Exception as e:
                logger.warning("Could not read slide_meta.json: %s", e)

        # Also load multimodal summary if available
        if self.summary_csv_path.exists():
            try:
                import pandas as pd
                df = pd.read_csv(self.summary_csv_path)
                for _, row in df.iterrows():
                    sid = str(row["slide_id"])
                    if sid not in manifest:
                        manifest[sid] = {}
                    manifest[sid].update({
                        "patient_id": str(row["patient_id"]),
                        "total_tissue_patches": int(row.get("total_tissue_patches", 0)),
                        "tumor_patches_annotated": int(row.get("tumor_patches_annotated", 0)),
                        "ground_truth_slide_label": str(row.get("ground_truth_slide_label", "unknown")),
                        "ground_truth_patient_stage": str(row.get("ground_truth_patient_stage", "unknown")),
                    })
            except Exception as e:
                logger.warning("Could not read summary CSV: %s", e)

        return manifest

    def get_patient_slides(self, patient_id: str) -> List[str]:
        """Returns sorted list of 5 slide IDs for the patient (node_0 to node_4)."""
        matching = [sid for sid in self._slide_cache.keys() if sid.startswith(patient_id)]
        if not matching:
            # Fallback to standard 5-node naming
            matching = [f"{patient_id}_node_{i}" for i in range(5)]
        return sorted(matching)

    def publish_slide_event(self, slide_id: str, patient_id: str, node_idx: int) -> Dict[str, Any]:
        """Publishes SLIDE_SCANNED and SLIDE_INFERENCE events to Kafka topics."""
        meta = self._slide_cache.get(slide_id, {})
        timestamp = time.time()

        slide_event = {
            "event_type": "SLIDE_SCANNED",
            "patient_id": patient_id,
            "slide_id": slide_id,
            "node_idx": node_idx,
            "total_nodes": 5,
            "total_tissue_patches": meta.get("total_tissue_patches", 2500),
            "tumor_patches_annotated": meta.get("tumor_patches_annotated", 0),
            "ground_truth_slide_label": meta.get("ground_truth_slide_label", "negative"),
            "timestamp": timestamp,
        }

        inference_job = {
            "job_type": "SLIDE_INFERENCE",
            "patient_id": patient_id,
            "slide_id": slide_id,
            "node_idx": node_idx,
            "total_nodes": 5,
            "timestamp": timestamp,
        }

        # 1. Publish to WSI slide events topic
        self.producer.send(KafkaStreamConfig.TOPIC_WSI_SLIDE_EVENTS, slide_event)
        # 2. Publish to Branch inference jobs topic
        self.producer.send(KafkaStreamConfig.TOPIC_BRANCH_INFERENCE_JOBS, inference_job)
        self.producer.flush()

        logger.info(
            "[Kafka Producer] Streamed Slide: %s (Node %d/5, Patient: %s)",
            slide_id, node_idx + 1, patient_id
        )
        return slide_event

    def stream_patient(self, patient_id: str, interval: float = 1.0) -> List[Dict[str, Any]]:
        """Sequentially streams the 5 lymph node slides of a patient."""
        slides = self.get_patient_slides(patient_id)
        events = []
        logger.info("Initiating stream for %s (%d lymph node slides)...", patient_id, len(slides))

        for idx, slide_id in enumerate(slides):
            node_idx = idx
            evt = self.publish_slide_event(slide_id=slide_id, patient_id=patient_id, node_idx=node_idx)
            events.append(evt)
            if idx < len(slides) - 1 and interval > 0:
                time.sleep(interval)

        logger.info("Completed streaming nodal series for %s.", patient_id)
        return events

    def close(self):
        self.producer.close()
