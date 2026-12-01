"""CSV, GeoJSON, and SQLite export utilities for KARAM AI missions."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from agents.base import MissionResult, ResponsePlan, SpatialReport


def detections_to_csv_bytes(spatial_report: SpatialReport) -> bytes:
    """Export georeferenced detection records as UTF-8 CSV bytes."""
    rows = [rec.to_dict() for rec in spatial_report.geo_records]
    if not rows:
        columns = [
            "id",
            "zone_id",
            "frame",
            "timestamp_sec",
            "timestamp",
            "class_name",
            "category",
            "confidence",
            "latitude",
            "longitude",
            "coord_source",
            "is_simulated_coord",
        ]
        return pd.DataFrame(columns=columns).to_csv(index=False).encode("utf-8")
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def response_plan_to_csv_bytes(response_plan: ResponsePlan) -> bytes:
    """Export prioritized emergency response actions as UTF-8 CSV bytes."""
    rows = [action.to_dict() for action in response_plan.actions]
    if not rows:
        columns = [
            "zone_id",
            "priority",
            "priority_score",
            "damage_level",
            "severity_score",
            "people",
            "vehicles",
            "buildings",
            "recommended_action",
            "assigned_base",
            "unit_type",
            "est_eta_min",
            "why_recommended",
        ]
        return pd.DataFrame(columns=columns).to_csv(index=False).encode("utf-8")
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def mission_to_geojson_bytes(mission: MissionResult) -> bytes:
    """Export detections, incident zones, and dispatch routes as RFC 7946 GeoJSON."""
    features: list[dict[str, Any]] = []
    actions_by_zone = {a.zone_id: a for a in mission.response_plan.actions}

    # Detection Point features
    for rec in mission.spatial_report.geo_records:
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [round(rec.longitude, 6), round(rec.latitude, 6)],
                },
                "properties": {
                    "feature_type": "detection",
                    "mission_id": mission.mission_id,
                    "detection_id": rec.detection_id,
                    "zone_id": rec.zone_id,
                    "class_name": rec.class_name,
                    "category": rec.category,
                    "confidence": round(rec.confidence, 3),
                    "frame": rec.frame_index,
                    "timestamp": rec.timestamp_label,
                    "coord_source": rec.coord_source,
                    "is_simulated_coord": rec.is_simulated_coord,
                },
            }
        )

    # Incident Zone Point features
    for zone in mission.spatial_report.incident_zones:
        action = actions_by_zone.get(zone.zone_id)
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [round(zone.center_lon, 6), round(zone.center_lat, 6)],
                },
                "properties": {
                    "feature_type": "incident_zone",
                    "mission_id": mission.mission_id,
                    "zone_id": zone.zone_id,
                    "priority": action.priority if action else "Unknown",
                    "damage_level": zone.damage_level,
                    "severity_score": round(zone.severity_score, 1),
                    "total_objects": zone.total_objects,
                    "people": zone.people_count,
                    "vehicles": zone.vehicle_count,
                    "buildings": zone.building_count,
                    "recommended_action": action.recommended_action if action else "",
                    "coord_source": zone.coord_source,
                    "is_simulated_coord": zone.is_simulated_coord,
                },
            }
        )

    # Dispatch Route LineString features
    for route in mission.response_plan.routes:
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [
                        [round(route.base_lon, 6), round(route.base_lat, 6)],
                        [round(route.target_lon, 6), round(route.target_lat, 6)],
                    ],
                },
                "properties": {
                    "feature_type": "dispatch_route",
                    "mission_id": mission.mission_id,
                    "zone_id": route.zone_id,
                    "priority": route.priority,
                    "base_name": route.base_name,
                    "unit_type": route.base_type,
                    "straight_km": round(route.straight_distance_km, 2),
                    "est_road_km": round(route.estimated_road_km, 2),
                    "est_eta_min": round(route.estimated_eta_min, 1),
                    "is_sample_base": route.is_sample_base,
                },
            }
        )

    collection = {
        "type": "FeatureCollection",
        "metadata": {
            "mission_id": mission.mission_id,
            "created_at": mission.created_at_iso,
            "source_name": mission.detection_summary.source_name,
            "coord_source": mission.spatial_report.telemetry.coord_source,
            "is_simulated_coord": mission.spatial_report.telemetry.is_simulated,
        },
        "features": features,
    }
    return json.dumps(collection, indent=2).encode("utf-8")


def _ensure_missions_table(conn: sqlite3.Connection) -> None:
    """Create the local SQLite missions table if it does not exist."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS missions (
            mission_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            source_name TEXT NOT NULL,
            media_type TEXT NOT NULL,
            model_used TEXT NOT NULL,
            total_detections INTEGER NOT NULL,
            damage_level TEXT NOT NULL,
            severity_score REAL NOT NULL,
            overall_priority TEXT NOT NULL,
            high_priority_zones INTEGER NOT NULL,
            coord_source TEXT NOT NULL,
            accuracy_status TEXT NOT NULL
        )
        """
    )


def save_mission_to_sqlite(mission: MissionResult, db_path: str | Path) -> None:
    """Persist a mission summary record into the local SQLite database."""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    acc_status = (
        mission.spatial_report.accuracy_report.status
        if mission.spatial_report.accuracy_report is not None
        else "UNVERIFIED"
    )
    high_count = mission.response_plan.priority_counts.get("High", 0)

    conn = sqlite3.connect(str(target))
    try:
        _ensure_missions_table(conn)
        conn.execute(
            """
            INSERT OR REPLACE INTO missions (
                mission_id, created_at, source_name, media_type, model_used,
                total_detections, damage_level, severity_score, overall_priority,
                high_priority_zones, coord_source, accuracy_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                mission.mission_id,
                mission.created_at_iso,
                mission.detection_summary.source_name,
                mission.detection_summary.media_type,
                mission.detection_summary.model_used,
                len(mission.detection_summary.detections),
                mission.damage_report.damage_level,
                float(mission.damage_report.severity_score),
                mission.response_plan.overall_priority,
                int(high_count),
                mission.spatial_report.telemetry.coord_source,
                acc_status,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def load_mission_history(db_path: str | Path, limit: int = 20) -> list[dict[str, Any]]:
    """Load recent mission summaries from the local SQLite database."""
    target = Path(db_path)
    if not target.exists():
        return []
    conn = sqlite3.connect(str(target))
    try:
        _ensure_missions_table(conn)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM missions ORDER BY created_at DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()
