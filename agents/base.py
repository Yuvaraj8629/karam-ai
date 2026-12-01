"""Shared data structures for KARAM AI agents."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class DetectionRecord:
    """Single detected object in an image or video frame."""

    detection_id: int
    frame_index: int
    timestamp_sec: float
    timestamp_label: str
    class_name: str
    category: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]
    center_xy: tuple[int, int]

    def to_dict(self) -> dict[str, Any]:
        """Convert detection record to a flat dictionary for tables and exports."""
        x1, y1, x2, y2 = self.bbox_xyxy
        cx, cy = self.center_xy
        return {
            "id": self.detection_id,
            "frame": self.frame_index,
            "timestamp_sec": round(self.timestamp_sec, 2),
            "timestamp": self.timestamp_label,
            "class_name": self.class_name,
            "category": self.category,
            "confidence": round(self.confidence, 3),
            "bbox": f"[{x1}, {y1}, {x2}, {y2}]",
            "center_x": cx,
            "center_y": cy,
        }


@dataclass(slots=True)
class DetectionSummary:
    """Aggregated detection output produced by the Detection Agent."""

    media_type: str  # "image" or "video"
    source_name: str
    model_used: str
    device_used: str
    image_width: int
    image_height: int
    frames_processed: int
    total_video_frames: int
    processing_seconds: float
    category_counts: dict[str, int] = field(default_factory=dict)
    detections: list[DetectionRecord] = field(default_factory=list)
    annotated_image_rgb: Any = None
    annotated_video_path: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_records_dicts(self) -> list[dict[str, Any]]:
        """Return all detections as flat dictionaries."""
        return [item.to_dict() for item in self.detections]

    def summary_dict(self) -> dict[str, Any]:
        """Return lightweight metadata summary without image arrays."""
        data = asdict(self)
        data.pop("annotated_image_rgb", None)
        return data


@dataclass(slots=True)
class TelemetryConfig:
    """Camera/drone metadata used by the Spatial Intelligence Agent."""

    center_lat: float
    center_lon: float
    altitude_m: float = 80.0
    fov_deg: float = 78.0
    heading_deg: float = 0.0
    coord_source: str = "SIMULATED SAMPLE TELEMETRY + GSD projection"
    is_simulated: bool = True


@dataclass(slots=True)
class DamageReport:
    """Output produced by Agent 2 (Damage Assessment Agent)."""

    damage_level: str  # Minimal, Moderate, Severe, Critical
    severity_score: float  # 0 to 100
    assessment_method: str
    edge_fragmentation_index: float
    flood_water_ratio: float
    smoke_haze_ratio: float
    fire_heat_ratio: float
    people_count: int
    vehicle_count: int
    building_count: int
    damaged_label_count: int
    reasons: list[str] = field(default_factory=list)
    frame_scores: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class GCPPoint:
    """Ground Control Point pairing pixel coordinates with reference GPS."""

    label: str
    pixel_x: float
    pixel_y: float
    true_lat: float
    true_lon: float
    is_sample: bool = True


@dataclass(slots=True)
class GeoDetectionRecord:
    """Georeferenced detection record linking pixel, time, and coordinates."""

    detection_id: int
    zone_id: str
    frame_index: int
    timestamp_sec: float
    timestamp_label: str
    class_name: str
    category: str
    confidence: float
    latitude: float
    longitude: float
    coord_source: str
    is_simulated_coord: bool
    center_x: int
    center_y: int

    def to_dict(self) -> dict[str, Any]:
        """Return flat dictionary for tables and CSV/GeoJSON exports."""
        return {
            "id": self.detection_id,
            "zone_id": self.zone_id,
            "frame": self.frame_index,
            "timestamp_sec": round(self.timestamp_sec, 2),
            "timestamp": self.timestamp_label,
            "class_name": self.class_name,
            "category": self.category,
            "confidence": round(self.confidence, 3),
            "latitude": round(self.latitude, 6),
            "longitude": round(self.longitude, 6),
            "coord_source": self.coord_source,
            "is_simulated_coord": self.is_simulated_coord,
        }


@dataclass(slots=True)
class IncidentZone:
    """Spatial cluster of detections forming an operational incident zone."""

    zone_id: str
    center_lat: float
    center_lon: float
    radius_m: float
    total_objects: int
    people_count: int
    vehicle_count: int
    building_count: int
    debris_count: int
    first_timestamp: str
    last_timestamp: str
    damage_level: str
    severity_score: float
    coord_source: str
    is_simulated_coord: bool

    def to_dict(self) -> dict[str, Any]:
        """Return flat dictionary representation of the zone."""
        return {
            "zone_id": self.zone_id,
            "center_lat": round(self.latitude_val(), 6),
            "center_lon": round(self.longitude_val(), 6),
            "radius_m": round(self.radius_m, 1),
            "total_objects": self.total_objects,
            "people": self.people_count,
            "vehicles": self.vehicle_count,
            "buildings": self.building_count,
            "debris": self.debris_count,
            "first_seen": self.first_timestamp,
            "last_seen": self.last_timestamp,
            "damage_level": self.damage_level,
            "severity_score": round(self.severity_score, 1),
            "coord_source": self.coord_source,
        }

    def latitude_val(self) -> float:
        return self.center_lat

    def longitude_val(self) -> float:
        return self.center_lon


@dataclass(slots=True)
class AccuracyReport:
    """Georeferencing accuracy audit against the 10-metre target."""

    status: str  # "UNVERIFIED", "VERIFIED_SAMPLE_BENCHMARK", or "VERIFIED"
    target_error_m: float
    gsd_m_per_px: float
    total_gcps: int
    mean_error_m: float | None = None
    rmse_m: float | None = None
    max_error_m: float | None = None
    within_10m_count: int = 0
    meets_10m_target: bool | None = None
    gcp_errors: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class SpatialReport:
    """Combined output produced by Agent 3 (Spatial Intelligence Agent)."""

    telemetry: TelemetryConfig
    geo_records: list[GeoDetectionRecord] = field(default_factory=list)
    incident_zones: list[IncidentZone] = field(default_factory=list)
    accuracy_report: AccuracyReport | None = None


@dataclass(slots=True)
class DispatchRoute:
    """Planned emergency dispatch route from a rescue base to an incident zone."""

    zone_id: str
    priority: str  # High, Medium, Low
    base_id: str
    base_name: str
    base_type: str
    base_lat: float
    base_lon: float
    target_lat: float
    target_lon: float
    straight_distance_km: float
    estimated_road_km: float
    estimated_eta_min: float
    units_assigned: int
    is_sample_base: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Return flat dictionary representation for UI tables."""
        return {
            "zone_id": self.zone_id,
            "priority": self.priority,
            "base_name": self.base_name,
            "unit_type": self.base_type,
            "units_assigned": self.units_assigned,
            "straight_km": round(self.straight_distance_km, 2),
            "est_road_km": round(self.estimated_road_km, 2),
            "est_eta_min": round(self.estimated_eta_min, 1),
            "is_sample_base": self.is_sample_base,
        }


@dataclass(slots=True)
class RescueAction:
    """Prioritized, explainable emergency response action for one incident zone."""

    zone_id: str
    priority: str  # High, Medium, Low
    priority_score: float
    damage_level: str
    severity_score: float
    people_count: int
    vehicle_count: int
    building_count: int
    recommended_action: str
    assigned_base: str
    assigned_unit_type: str
    est_eta_min: float | None
    explanation_factors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return flat dictionary for tables and CSV export."""
        return {
            "zone_id": self.zone_id,
            "priority": self.priority,
            "priority_score": round(self.priority_score, 1),
            "damage_level": self.damage_level,
            "severity_score": round(self.severity_score, 1),
            "people": self.people_count,
            "vehicles": self.vehicle_count,
            "buildings": self.building_count,
            "recommended_action": self.recommended_action,
            "assigned_base": self.assigned_base,
            "unit_type": self.assigned_unit_type,
            "est_eta_min": round(self.est_eta_min, 1) if self.est_eta_min is not None else None,
            "why_recommended": " | ".join(self.explanation_factors),
        }


@dataclass(slots=True)
class ResponsePlan:
    """Output produced by Agent 4 (Emergency Response Planning Agent)."""

    overall_priority: str  # High, Medium, Low
    actions: list[RescueAction] = field(default_factory=list)
    routes: list[DispatchRoute] = field(default_factory=list)
    priority_counts: dict[str, int] = field(default_factory=dict)
    executive_summary: str = ""
    planning_notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class AgentTraceStep:
    """Single step recorded by the 4-Agent Orchestrator."""

    agent_number: int
    agent_name: str
    status: str
    duration_sec: float
    summary: str


@dataclass(slots=True)
class MissionResult:
    """Complete end-to-end result across all 4 KARAM AI agents."""

    mission_id: str
    created_at_iso: str
    detection_summary: DetectionSummary
    damage_report: DamageReport
    spatial_report: SpatialReport
    response_plan: ResponsePlan
    agent_trace: list[AgentTraceStep] = field(default_factory=list)
