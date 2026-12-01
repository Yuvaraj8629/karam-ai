"""Phase 4 tests for EmergencyResponseAgent, orchestrator, exporter, and UI."""

from __future__ import annotations

import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from agents.base import (
    DetectionRecord,
    DetectionSummary,
    TelemetryConfig,
)
from agents.response_agent import EmergencyResponseAgent
from core.exporter import (
    detections_to_csv_bytes,
    load_mission_history,
    mission_to_geojson_bytes,
    response_plan_to_csv_bytes,
    save_mission_to_sqlite,
)
from core.map_utils import build_disaster_map
from core.orchestrator import run_post_detection_pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Phase4ResponseTests(unittest.TestCase):
    """Verify Phase 4 Emergency Response Agent, Orchestrator, Exports, and UI."""

    def _build_sample_detection_summary(self) -> DetectionSummary:
        detections = [
            DetectionRecord(
                detection_id=1,
                frame_index=0,
                timestamp_sec=0.0,
                timestamp_label="00:00.00",
                class_name="person",
                category="person",
                confidence=0.92,
                bbox_xyxy=(100, 100, 140, 180),
                center_xy=(120, 140),
            ),
            DetectionRecord(
                detection_id=2,
                frame_index=0,
                timestamp_sec=0.0,
                timestamp_label="00:00.00",
                class_name="person",
                category="person",
                confidence=0.88,
                bbox_xyxy=(130, 110, 170, 190),
                center_xy=(150, 150),
            ),
            DetectionRecord(
                detection_id=3,
                frame_index=0,
                timestamp_sec=0.0,
                timestamp_label="00:00.00",
                class_name="debris",
                category="debris",
                confidence=0.71,
                bbox_xyxy=(110, 140, 220, 230),
                center_xy=(165, 185),
            ),
            DetectionRecord(
                detection_id=4,
                frame_index=10,
                timestamp_sec=1.0,
                timestamp_label="00:01.00",
                class_name="car",
                category="vehicle",
                confidence=0.81,
                bbox_xyxy=(800, 420, 910, 500),
                center_xy=(855, 460),
            ),
        ]
        return DetectionSummary(
            media_type="video",
            source_name="drone_clip.mp4",
            model_used="YOLO-World (yolov8s-worldv2)",
            device_used="cpu",
            image_width=960,
            image_height=540,
            frames_processed=2,
            total_video_frames=12,
            processing_seconds=0.85,
            category_counts={"person": 2, "debris": 1, "vehicle": 1},
            detections=detections,
        )

    def test_orchestrator_response_plan_and_exports(self) -> None:
        summary = self._build_sample_detection_summary()
        telemetry = TelemetryConfig(center_lat=13.0827, center_lon=80.2707)
        bases = json.loads(
            (PROJECT_ROOT / "data" / "resources.json").read_text(encoding="utf-8")
        )["bases"]

        rng = np.random.default_rng(7)
        noisy_frame = rng.integers(0, 255, size=(540, 960, 3), dtype=np.uint8)

        mission = run_post_detection_pipeline(
            detection_summary=summary,
            telemetry=telemetry,
            bases=bases,
            image_bgr=noisy_frame,
        )

        self.assertEqual(len(mission.agent_trace), 4)
        self.assertEqual([s.agent_number for s in mission.agent_trace], [1, 2, 3, 4])

        plan = mission.response_plan
        self.assertEqual(plan.overall_priority, "High")
        self.assertGreaterEqual(len(plan.actions), 2)
        self.assertEqual(plan.actions[0].priority, "High")
        self.assertTrue(len(plan.actions[0].explanation_factors) >= 2)
        self.assertEqual(len(plan.routes), len(plan.actions))

        # Check map builds cleanly with dispatch routes
        fmap = build_disaster_map(
            mission.spatial_report,
            sample_bases=bases,
            response_plan=plan,
        )
        html = fmap.get_root().render()
        self.assertIn("Dispatch Route", html)

        # CSV exports
        det_csv = detections_to_csv_bytes(mission.spatial_report)
        det_df = pd.read_csv(io.BytesIO(det_csv))
        self.assertEqual(len(det_df), 4)
        self.assertIn("latitude", det_df.columns)

        resp_csv = response_plan_to_csv_bytes(plan)
        resp_df = pd.read_csv(io.BytesIO(resp_csv))
        self.assertEqual(len(resp_df), len(plan.actions))
        self.assertIn("why_recommended", resp_df.columns)

        # GeoJSON export
        geojson_raw = mission_to_geojson_bytes(mission).decode("utf-8")
        gj = json.loads(geojson_raw)
        self.assertEqual(gj["type"], "FeatureCollection")
        feature_types = {f["properties"]["feature_type"] for f in gj["features"]}
        self.assertEqual(
            feature_types, {"detection", "incident_zone", "dispatch_route"}
        )

        # SQLite persistence
        with TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "test_karam.db"
            save_mission_to_sqlite(mission, db_file)
            rows = load_mission_history(db_file)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["mission_id"], mission.mission_id)
            self.assertEqual(rows[0]["overall_priority"], "High")

    def test_unit_exhaustion_falls_back_to_mutual_aid(self) -> None:
        summary = self._build_sample_detection_summary()
        telemetry = TelemetryConfig(center_lat=13.0827, center_lon=80.2707)
        tiny_bases = [
            {
                "base_id": "ONLY-1",
                "name": "Single Unit Camp",
                "type": "Search & Rescue",
                "latitude": 13.083,
                "longitude": 80.271,
                "available_units": 1,
                "is_sample": True,
            }
        ]
        mission = run_post_detection_pipeline(
            detection_summary=summary,
            telemetry=telemetry,
            bases=tiny_bases,
            image_bgr=np.zeros((540, 960, 3), dtype=np.uint8),
        )
        self.assertEqual(len(mission.response_plan.routes), 1)
        self.assertEqual(
            mission.response_plan.actions[1].assigned_base, "Mutual Aid Required"
        )

    def test_streamlit_phase4_views_render_cleanly(self) -> None:
        app_path = str(PROJECT_ROOT / "app.py")
        at = AppTest.from_file(app_path).run(timeout=30)
        self.assertFalse(at.exception)

        # Populate a mission in session state and verify Response & Exports + 4-Agent Pipeline views
        summary = self._build_sample_detection_summary()
        bases = json.loads(
            (PROJECT_ROOT / "data" / "resources.json").read_text(encoding="utf-8")
        )["bases"]
        mission = run_post_detection_pipeline(
            detection_summary=summary,
            telemetry=TelemetryConfig(center_lat=13.0827, center_lon=80.2707),
            bases=bases,
            image_bgr=np.zeros((540, 960, 3), dtype=np.uint8),
        )
        at.session_state["active_detection_summary"] = summary
        at.session_state["active_damage_report"] = mission.damage_report
        at.session_state["active_spatial_report"] = mission.spatial_report
        at.session_state["active_response_plan"] = mission.response_plan
        at.session_state["active_mission_result"] = mission

        at.segmented_control(key="active_view_selector").set_value(
            "Emergency Response & Exports"
        ).run(timeout=30)
        self.assertFalse(at.exception)

        at.segmented_control(key="active_view_selector").set_value(
            "4-Agent Pipeline"
        ).run(timeout=30)
        self.assertFalse(at.exception)


if __name__ == "__main__":
    unittest.main()
