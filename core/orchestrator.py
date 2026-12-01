"""4-Agent Orchestrator coordinating Detection -> Damage -> Spatial -> Response."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from agents.base import (
    AgentTraceStep,
    DamageReport,
    DetectionSummary,
    GCPPoint,
    MissionResult,
    TelemetryConfig,
)
from agents.damage_agent import DamageAssessmentAgent
from agents.response_agent import EmergencyResponseAgent
from agents.spatial_agent import SpatialIntelligenceAgent


def run_post_detection_pipeline(
    detection_summary: DetectionSummary,
    telemetry: TelemetryConfig,
    bases: list[dict[str, Any]],
    image_bgr: np.ndarray | None = None,
    video_path: str | Path | None = None,
    gcps: list[GCPPoint] | None = None,
    existing_damage_report: DamageReport | None = None,
    cluster_radius_m: float = 25.0,
) -> MissionResult:
    """Run Agents 2 -> 3 -> 4 (plus recorded Agent 1 trace) into a MissionResult."""
    trace: list[AgentTraceStep] = [
        AgentTraceStep(
            agent_number=1,
            agent_name="Detection Agent",
            status="Completed",
            duration_sec=round(detection_summary.processing_seconds, 2),
            summary=(
                f"Processed {detection_summary.frames_processed} frame(s) via "
                f"{detection_summary.model_used}; found {len(detection_summary.detections)} object(s)."
            ),
        )
    ]

    # Agent 2: Damage Assessment
    t2 = time.perf_counter()
    if existing_damage_report is not None:
        damage_report = existing_damage_report
    else:
        damage_report = DamageAssessmentAgent().assess(
            detection_summary=detection_summary,
            image_bgr=image_bgr,
            video_path=video_path,
        )
    d2 = round(time.perf_counter() - t2, 3)
    trace.append(
        AgentTraceStep(
            agent_number=2,
            agent_name="Damage Assessment Agent",
            status="Completed",
            duration_sec=d2,
            summary=(
                f"Assessed damage as {damage_report.damage_level} "
                f"({damage_report.severity_score:.1f}/100) using CV heuristics + object context."
            ),
        )
    )

    # Agent 3: Spatial Intelligence
    t3 = time.perf_counter()
    spatial_report = SpatialIntelligenceAgent().analyze(
        detection_summary=detection_summary,
        damage_report=damage_report,
        telemetry=telemetry,
        cluster_radius_m=cluster_radius_m,
        gcps=gcps or [],
    )
    d3 = round(time.perf_counter() - t3, 3)
    acc_status = (
        spatial_report.accuracy_report.status
        if spatial_report.accuracy_report is not None
        else "UNVERIFIED"
    )
    trace.append(
        AgentTraceStep(
            agent_number=3,
            agent_name="Spatial Intelligence Agent",
            status="Completed",
            duration_sec=d3,
            summary=(
                f"Georeferenced {len(spatial_report.geo_records)} record(s) into "
                f"{len(spatial_report.incident_zones)} zone(s); accuracy status: {acc_status}."
            ),
        )
    )

    # Agent 4: Emergency Response Planning
    t4 = time.perf_counter()
    response_plan = EmergencyResponseAgent().plan(
        spatial_report=spatial_report,
        damage_report=damage_report,
        bases=bases,
    )
    d4 = round(time.perf_counter() - t4, 3)
    trace.append(
        AgentTraceStep(
            agent_number=4,
            agent_name="Emergency Response Planning Agent",
            status="Completed",
            duration_sec=d4,
            summary=(
                f"Ranked {len(response_plan.actions)} zone(s) (Overall: {response_plan.overall_priority}); "
                f"planned {len(response_plan.routes)} dispatch route(s)."
            ),
        )
    )

    mission_id = f"KARAM-{uuid.uuid4().hex[:8].upper()}"
    created_at_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    return MissionResult(
        mission_id=mission_id,
        created_at_iso=created_at_iso,
        detection_summary=detection_summary,
        damage_report=damage_report,
        spatial_report=spatial_report,
        response_plan=response_plan,
        agent_trace=trace,
    )
