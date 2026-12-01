"""Phase 3 tests for DamageAssessmentAgent, SpatialIntelligenceAgent, geo_utils, map_utils, and UI."""

from __future__ import annotations

import io
import json
import unittest
from pathlib import Path

import folium
import numpy as np
from PIL import Image
from PIL.TiffImagePlugin import IFDRational
from streamlit.testing.v1 import AppTest

from agents.base import DetectionRecord, DetectionSummary, GCPPoint, TelemetryConfig
from agents.damage_agent import DamageAssessmentAgent
from agents.spatial_agent import SpatialIntelligenceAgent
from core.geo_utils import (
    evaluate_gcp_accuracy,
    extract_exif_gps,
    haversine_meters,
    pixel_to_gps,
)
from core.map_utils import build_disaster_map

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Phase3AgentsTests(unittest.TestCase):
    """Verify Phase 3 Damage, Spatial, Geo, Map, and Streamlit integration."""

    def test_pixel_to_gps_and_haversine(self) -> None:
        tel = TelemetryConfig(
            center_lat=13.0827,
            center_lon=80.2707,
            altitude_m=80.0,
            fov_deg=78.0,
            heading_deg=0.0,
        )
        lat_c, lon_c = pixel_to_gps(480, 270, 960, 540, tel)
        self.assertAlmostEqual(lat_c, 13.0827, places=6)
        self.assertAlmostEqual(lon_c, 80.2707, places=6)

        # Moving top of image (y=0) with heading=0 should move North (higher latitude)
        lat_n, lon_n = pixel_to_gps(480, 0, 960, 540, tel)
        self.assertGreater(lat_n, lat_c)
        self.assertAlmostEqual(lon_n, lon_c, places=6)

        dist = haversine_meters(lat_c, lon_c, lat_n, lon_n)
        self.assertGreater(dist, 20.0)
        self.assertLess(dist, 60.0)

    def test_exif_gps_extraction_absent_and_present(self) -> None:
        img = Image.new("RGB", (64, 64), color=(100, 120, 140))
        no_exif_buf = io.BytesIO()
        img.save(no_exif_buf, format="JPEG")
        self.assertIsNone(extract_exif_gps(no_exif_buf.getvalue()))

        # Embed valid GPS IFD (13.0827 N, 80.2707 E)
        exif = img.getexif()
        exif[0x8825] = {
            1: "N",
            2: (IFDRational(13, 1), IFDRational(4, 1), IFDRational(5772, 100)),
            3: "E",
            4: (IFDRational(80, 1), IFDRational(16, 1), IFDRational(1452, 100)),
            6: IFDRational(80, 1),
        }
        with_exif_buf = io.BytesIO()
        img.save(with_exif_buf, format="JPEG", exif=exif.tobytes())
        gps = extract_exif_gps(with_exif_buf.getvalue())
        self.assertIsNotNone(gps)
        assert gps is not None
        self.assertAlmostEqual(gps["latitude"], 13.0827, places=4)
        self.assertAlmostEqual(gps["longitude"], 80.2707, places=4)
        self.assertAlmostEqual(gps["altitude_m"], 80.0, places=1)

    def test_gcp_accuracy_honesty_and_sample_benchmark(self) -> None:
        tel = TelemetryConfig(center_lat=13.0827, center_lon=80.2707)
        unverified = evaluate_gcp_accuracy(
            gcps=[],
            image_width=960,
            image_height=540,
            telemetry=tel,
        )
        self.assertEqual(unverified.status, "UNVERIFIED")
        self.assertIsNone(unverified.meets_10m_target)
        self.assertIsNone(unverified.mean_error_m)

        bench_path = PROJECT_ROOT / "data" / "samples" / "sample_gcp_benchmark.json"
        bench = json.loads(bench_path.read_text(encoding="utf-8"))
        t_raw = bench["telemetry"]
        bench_tel = TelemetryConfig(
            center_lat=t_raw["center_lat"],
            center_lon=t_raw["center_lon"],
            altitude_m=t_raw["altitude_m"],
            fov_deg=t_raw["fov_deg"],
            heading_deg=t_raw["heading_deg"],
        )
        gcps = [
            GCPPoint(
                label=g["label"],
                pixel_x=g["pixel_x"],
                pixel_y=g["pixel_y"],
                true_lat=g["true_lat"],
                true_lon=g["true_lon"],
                is_sample=g["is_sample"],
            )
            for g in bench["gcps"]
        ]
        verified = evaluate_gcp_accuracy(
            gcps=gcps,
            image_width=t_raw["image_width"],
            image_height=t_raw["image_height"],
            telemetry=bench_tel,
        )
        self.assertEqual(verified.status, "VERIFIED_SAMPLE_BENCHMARK")
        self.assertIsNotNone(verified.mean_error_m)
        assert verified.mean_error_m is not None
        self.assertLessEqual(verified.mean_error_m, 10.0)
        self.assertTrue(verified.meets_10m_target)

    def test_damage_and_spatial_agents_and_map(self) -> None:
        smooth_img = np.full((540, 960, 3), 180, dtype=np.uint8)
        empty_summary = DetectionSummary(
            media_type="image",
            source_name="calm.jpg",
            model_used="YOLOv8n",
            device_used="cpu",
            image_width=960,
            image_height=540,
            frames_processed=1,
            total_video_frames=1,
            processing_seconds=0.1,
            category_counts={},
            detections=[],
        )
        damage_agent = DamageAssessmentAgent()
        calm_report = damage_agent.assess(empty_summary, image_bgr=smooth_img)
        self.assertEqual(calm_report.damage_level, "Minimal")

        # High-chaos image + detections
        rng = np.random.default_rng(42)
        noisy_img = rng.integers(0, 255, size=(540, 960, 3), dtype=np.uint8)
        detections = [
            DetectionRecord(
                detection_id=1,
                frame_index=0,
                timestamp_sec=0.0,
                timestamp_label="00:00.00",
                class_name="person",
                category="person",
                confidence=0.91,
                bbox_xyxy=(100, 100, 140, 180),
                center_xy=(120, 140),
            ),
            DetectionRecord(
                detection_id=2,
                frame_index=0,
                timestamp_sec=0.0,
                timestamp_label="00:00.00",
                class_name="damaged building",
                category="building",
                confidence=0.72,
                bbox_xyxy=(110, 120, 220, 240),
                center_xy=(165, 180),
            ),
            DetectionRecord(
                detection_id=3,
                frame_index=0,
                timestamp_sec=0.0,
                timestamp_label="00:00.00",
                class_name="debris",
                category="debris",
                confidence=0.65,
                bbox_xyxy=(780, 420, 900, 510),
                center_xy=(840, 465),
            ),
        ]
        severe_summary = DetectionSummary(
            media_type="image",
            source_name="disaster.jpg",
            model_used="YOLO-World",
            device_used="cpu",
            image_width=960,
            image_height=540,
            frames_processed=1,
            total_video_frames=1,
            processing_seconds=0.2,
            category_counts={"person": 1, "building": 1, "debris": 1},
            detections=detections,
        )
        severe_report = damage_agent.assess(severe_summary, image_bgr=noisy_img)
        self.assertGreater(severe_report.severity_score, calm_report.severity_score)
        self.assertIn(severe_report.damage_level, {"Moderate", "Severe", "Critical"})

        tel = TelemetryConfig(center_lat=13.0827, center_lon=80.2707)
        spatial_agent = SpatialIntelligenceAgent()
        spatial_report = spatial_agent.analyze(
            detection_summary=severe_summary,
            damage_report=severe_report,
            telemetry=tel,
            cluster_radius_m=25.0,
        )
        self.assertEqual(len(spatial_report.geo_records), 3)
        self.assertGreaterEqual(len(spatial_report.incident_zones), 2)
        self.assertIsNotNone(spatial_report.accuracy_report)
        assert spatial_report.accuracy_report is not None
        self.assertEqual(spatial_report.accuracy_report.status, "UNVERIFIED")

        resources = json.loads((PROJECT_ROOT / "data" / "resources.json").read_text(encoding="utf-8"))
        fmap = build_disaster_map(spatial_report, sample_bases=resources["bases"])
        self.assertIsInstance(fmap, folium.Map)

    def test_streamlit_phase3_benchmark_button(self) -> None:
        app_path = str(PROJECT_ROOT / "app.py")
        at = AppTest.from_file(app_path).run(timeout=30)
        self.assertFalse(at.exception)

        at.segmented_control(key="active_view_selector").set_value("Damage & Spatial Map").run(timeout=30)
        self.assertFalse(at.exception)

        at.segmented_control(key="active_view_selector").set_value("Accuracy Audit (10 m)").run(timeout=30)
        self.assertFalse(at.exception)

        at.button(key="run_sample_gcp_btn").click().run(timeout=30)
        self.assertFalse(at.exception)
        self.assertIsNotNone(at.session_state["benchmark_accuracy_report"])


if __name__ == "__main__":
    unittest.main()
