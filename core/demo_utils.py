"""One-click simulated sample disaster demo scenario for KARAM AI (Phase 5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from agents.base import (
    DetectionRecord,
    DetectionSummary,
    GCPPoint,
    MissionResult,
    TelemetryConfig,
)
from core.orchestrator import run_post_detection_pipeline
from core.video_utils import draw_detections_on_frame


def create_sample_scene_bgr(width: int = 960, height: int = 540) -> np.ndarray:
    """Create a synthetic aerial-style sample disaster scene for offline demo testing."""
    canvas = np.full((height, width, 3), (78, 86, 74), dtype=np.uint8)

    # Roads (dark asphalt crossroad)
    cv2.rectangle(canvas, (0, 225), (width, 305), (56, 58, 60), -1)
    cv2.rectangle(canvas, (430, 0), (525, height), (56, 58, 60), -1)
    # Dashed lane markings
    for x in range(20, width, 60):
        cv2.line(canvas, (x, 265), (x + 30, 265), (210, 210, 190), 2)

    # Floodwater patch (SW quadrant)
    cv2.ellipse(canvas, (230, 415), (175, 85), 8, 0, 360, (118, 108, 72), -1)

    # Intact & damaged structures
    cv2.rectangle(canvas, (85, 65), (235, 190), (145, 140, 132), -1)
    cv2.rectangle(canvas, (640, 55), (840, 195), (125, 118, 112), -1)
    # Debris / rubble cluster near damaged building
    rng = np.random.default_rng(101)
    for _ in range(95):
        rx = int(rng.integers(100, 260))
        ry = int(rng.integers(320, 460))
        rw = int(rng.integers(8, 28))
        rh = int(rng.integers(6, 22))
        shade = int(rng.integers(85, 165))
        cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), (shade, shade - 5, shade - 10), -1)

    # Vehicles
    cv2.rectangle(canvas, (560, 240), (635, 280), (195, 195, 205), -1)
    cv2.rectangle(canvas, (760, 370), (850, 425), (165, 115, 70), -1)

    # People markers in scene
    for px, py in [(165, 360), (200, 382), (710, 268)]:
        cv2.circle(canvas, (px, py), 8, (220, 220, 235), -1)

    # Watermark banner noting synthetic sample image
    cv2.putText(
        canvas,
        "SIMULATED SAMPLE DISASTER SCENE (DEMO)",
        (18, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )
    return canvas


def build_sample_demo_mission(
    sample_gcp_path: Path,
    bases: list[dict[str, Any]],
) -> tuple[np.ndarray, MissionResult]:
    """Build a complete simulated 4-agent demo MissionResult with sample GCPs."""
    bench = json.loads(sample_gcp_path.read_text(encoding="utf-8"))
    t_raw = bench["telemetry"]
    width = int(t_raw["image_width"])
    height = int(t_raw["image_height"])

    scene_bgr = create_sample_scene_bgr(width=width, height=height)

    sample_boxes = [
        ((150, 342, 180, 378), "person", "person", 0.91),
        ((185, 364, 215, 400), "person", "person", 0.87),
        ((105, 325, 255, 455), "debris", "debris", 0.79),
        ((85, 65, 235, 190), "damaged building", "building", 0.83),
        ((695, 252, 725, 286), "person", "person", 0.84),
        ((560, 240, 635, 280), "car", "vehicle", 0.89),
        ((640, 55, 840, 195), "building", "building", 0.86),
        ((760, 370, 850, 425), "truck", "vehicle", 0.82),
    ]

    annotated_bgr = draw_detections_on_frame(scene_bgr, sample_boxes)
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    original_rgb = cv2.cvtColor(scene_bgr, cv2.COLOR_BGR2RGB)

    records: list[DetectionRecord] = []
    counts: dict[str, int] = {}
    for idx, (bbox, cls_name, cat, conf) in enumerate(sample_boxes, start=1):
        x1, y1, x2, y2 = bbox
        counts[cat] = counts.get(cat, 0) + 1
        records.append(
            DetectionRecord(
                detection_id=idx,
                frame_index=0,
                timestamp_sec=0.0,
                timestamp_label="00:00.00",
                class_name=cls_name,
                category=cat,
                confidence=conf,
                bbox_xyxy=bbox,
                center_xy=((x1 + x2) // 2, (y1 + y2) // 2),
            )
        )

    detection_summary = DetectionSummary(
        media_type="image",
        source_name="SIMULATED_SAMPLE_DISASTER_SCENE.png",
        model_used="Sample Demo Detections (Simulated)",
        device_used="local",
        image_width=width,
        image_height=height,
        frames_processed=1,
        total_video_frames=1,
        processing_seconds=0.05,
        category_counts=counts,
        detections=records,
        annotated_image_rgb=annotated_rgb,
        notes=[
            "Simulated sample scenario for rapid demonstration of all 4 KARAM AI agents."
        ],
    )

    telemetry = TelemetryConfig(
        center_lat=float(t_raw["center_lat"]),
        center_lon=float(t_raw["center_lon"]),
        altitude_m=float(t_raw["altitude_m"]),
        fov_deg=float(t_raw["fov_deg"]),
        heading_deg=float(t_raw["heading_deg"]),
        coord_source="SIMULATED SAMPLE DEMO + GSD projection",
        is_simulated=True,
    )

    gcps = [
        GCPPoint(
            label=str(item["label"]),
            pixel_x=float(item["pixel_x"]),
            pixel_y=float(item["pixel_y"]),
            true_lat=float(item["true_lat"]),
            true_lon=float(item["true_lon"]),
            is_sample=bool(item.get("is_sample", True)),
        )
        for item in bench["gcps"]
    ]

    mission = run_post_detection_pipeline(
        detection_summary=detection_summary,
        telemetry=telemetry,
        bases=bases,
        image_bgr=scene_bgr,
        gcps=gcps,
    )
    return original_rgb, mission
