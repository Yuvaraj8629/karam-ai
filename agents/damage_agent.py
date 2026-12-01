"""Agent 2: Damage Assessment Agent (rule-based CV heuristics + YOLO context)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from agents.base import DamageReport, DetectionSummary


def _compute_frame_visual_cues(frame_bgr: np.ndarray) -> dict[str, float]:
    """Extract normalized visual disaster cues from a single BGR frame."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    total_pixels = float(gray.shape[0] * gray.shape[1]) or 1.0

    # Edge fragmentation proxy (rubble / shattered structures raise edge density)
    edges = cv2.Canny(gray, 80, 180)
    edge_density = float(np.count_nonzero(edges)) / total_pixels
    edge_fragmentation = min(1.0, edge_density / 0.22)

    # Turbid floodwater / muddy standing water (moderate-low saturation brownish/slate)
    h, s, v = cv2.split(hsv)
    flood_mask = (
        ((h >= 12) & (h <= 32) & (s >= 35) & (s <= 145) & (v >= 45) & (v <= 175))
        | ((h >= 85) & (h <= 115) & (s >= 30) & (s <= 130) & (v >= 40) & (v <= 165))
    )
    flood_ratio = float(np.count_nonzero(flood_mask)) / total_pixels

    # Smoke / ash haze (low saturation grey with mid-to-high brightness)
    smoke_mask = (s <= 28) & (v >= 110) & (v <= 220)
    smoke_ratio = float(np.count_nonzero(smoke_mask)) / total_pixels

    # Active fire / intense heat-glow colors (high saturation orange/red/yellow)
    fire_mask = ((h <= 20) | (h >= 165)) & (s >= 150) & (v >= 160)
    fire_ratio = float(np.count_nonzero(fire_mask)) / total_pixels

    return {
        "edge_fragmentation": round(edge_fragmentation, 3),
        "flood_water_ratio": round(flood_ratio, 3),
        "smoke_haze_ratio": round(smoke_ratio, 3),
        "fire_heat_ratio": round(fire_ratio, 3),
    }


def _classify_damage_level(score: float) -> str:
    """Map numeric 0-100 severity score to discrete damage level."""
    if score >= 75.0:
        return "Critical"
    if score >= 50.0:
        return "Severe"
    if score >= 25.0:
        return "Moderate"
    return "Minimal"


class DamageAssessmentAgent:
    """Agent 2: Evaluates scene damage severity from visual cues and detections."""

    ASSESSMENT_METHOD = (
        "Rule-based OpenCV visual heuristics (edge fragmentation, flood/smoke/fire color cues) "
        "+ Agent 1 detection context (not a fine-tuned structural damage classifier)"
    )

    def assess(
        self,
        detection_summary: DetectionSummary,
        image_bgr: np.ndarray | None = None,
        video_path: str | Path | None = None,
    ) -> DamageReport:
        """Compute damage level, severity score, and explainable reasons."""
        sampled_frames: list[tuple[int, np.ndarray]] = []

        if image_bgr is not None:
            sampled_frames.append((0, image_bgr))
        elif video_path is not None and Path(video_path).exists():
            cap = cv2.VideoCapture(str(video_path))
            try:
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                max_samples = 8
                step = max(1, total // max_samples) if total > max_samples else 1
                idx = 0
                while len(sampled_frames) < max_samples:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if idx % step == 0:
                        sampled_frames.append((idx, frame))
                    idx += 1
            finally:
                cap.release()

        frame_scores: list[dict[str, Any]] = []
        if sampled_frames:
            cues_list = []
            for f_idx, frame in sampled_frames:
                cues = _compute_frame_visual_cues(frame)
                cues_list.append(cues)
                frame_scores.append({"sample_index": f_idx, **cues})

            avg_edge = sum(c["edge_fragmentation"] for c in cues_list) / len(cues_list)
            avg_flood = sum(c["flood_water_ratio"] for c in cues_list) / len(cues_list)
            avg_smoke = sum(c["smoke_haze_ratio"] for c in cues_list) / len(cues_list)
            avg_fire = sum(c["fire_heat_ratio"] for c in cues_list) / len(cues_list)
        else:
            avg_edge = avg_flood = avg_smoke = avg_fire = 0.0

        counts = detection_summary.category_counts
        people_count = counts.get("person", 0)
        vehicle_count = counts.get("vehicle", 0)
        building_count = counts.get("building", 0)
        debris_count = counts.get("debris", 0)
        damaged_label_count = sum(
            1
            for d in detection_summary.detections
            if "damaged" in d.class_name.lower() or d.category == "debris"
        )

        # Transparent additive severity scoring (capped at 100)
        edge_pts = min(35.0, avg_edge * 35.0)
        env_pts = min(
            25.0,
            (avg_flood * 32.0) + (avg_smoke * 22.0) + (min(1.0, avg_fire * 8.0) * 25.0),
        )
        damage_obj_pts = min(25.0, damaged_label_count * 8.0 + debris_count * 4.0)
        human_pts = min(15.0, people_count * 4.0)
        vehicle_pts = min(5.0, vehicle_count * 1.5)

        severity_score = round(
            min(100.0, edge_pts + env_pts + damage_obj_pts + human_pts + vehicle_pts),
            1,
        )
        damage_level = _classify_damage_level(severity_score)

        reasons: list[str] = [
            f"Visual edge fragmentation index: {avg_edge:.2f} (+{edge_pts:.1f} severity pts).",
        ]
        if avg_flood >= 0.08:
            reasons.append(
                f"Flood/turbid-water color ratio detected across {avg_flood * 100:.1f}% of pixels."
            )
        if avg_smoke >= 0.12:
            reasons.append(
                f"Smoke/ash haze color signature across {avg_smoke * 100:.1f}% of pixels."
            )
        if avg_fire >= 0.01:
            reasons.append(
                f"High-saturation fire/heat color signature across {avg_fire * 100:.1f}% of pixels."
            )
        if damaged_label_count > 0:
            reasons.append(
                f"Detected {damaged_label_count} damaged-structure / debris object(s) (+{damage_obj_pts:.1f} pts)."
            )
        if people_count > 0:
            reasons.append(
                f"Detected {people_count} person record(s) indicating potential human exposure (+{human_pts:.1f} pts)."
            )
        if building_count > 0 or vehicle_count > 0:
            reasons.append(
                f"Scene includes {building_count} building and {vehicle_count} vehicle detection(s)."
            )

        return DamageReport(
            damage_level=damage_level,
            severity_score=severity_score,
            assessment_method=self.ASSESSMENT_METHOD,
            edge_fragmentation_index=round(avg_edge, 3),
            flood_water_ratio=round(avg_flood, 3),
            smoke_haze_ratio=round(avg_smoke, 3),
            fire_heat_ratio=round(avg_fire, 3),
            people_count=people_count,
            vehicle_count=vehicle_count,
            building_count=building_count,
            damaged_label_count=damaged_label_count,
            reasons=reasons,
            frame_scores=frame_scores,
        )
