"""Agent 3: Spatial Intelligence Agent for georeferencing, clustering, and accuracy audit."""

from __future__ import annotations

from collections import Counter

from agents.base import (
    DamageReport,
    DetectionSummary,
    GCPPoint,
    GeoDetectionRecord,
    IncidentZone,
    SpatialReport,
    TelemetryConfig,
)
from core.geo_utils import (
    evaluate_gcp_accuracy,
    haversine_meters,
    pixel_to_gps,
)


def _zone_severity(base_score: float, people: int, debris: int) -> tuple[float, str]:
    """Adjust scene severity slightly per zone based on local people and debris density."""
    adjusted = min(100.0, max(0.0, base_score + min(12.0, people * 2.5 + debris * 3.0) - 4.0))
    if adjusted >= 75.0:
        level = "Critical"
    elif adjusted >= 50.0:
        level = "Severe"
    elif adjusted >= 25.0:
        level = "Moderate"
    else:
        level = "Minimal"
    return round(adjusted, 1), level


class SpatialIntelligenceAgent:
    """Agent 3: Converts pixel detections into geospatial records and incident zones."""

    def analyze(
        self,
        detection_summary: DetectionSummary,
        damage_report: DamageReport,
        telemetry: TelemetryConfig,
        cluster_radius_m: float = 25.0,
        gcps: list[GCPPoint] | None = None,
    ) -> SpatialReport:
        """Georeference detections, cluster incident zones, and run GCP accuracy check."""
        img_w = max(1, detection_summary.image_width)
        img_h = max(1, detection_summary.image_height)

        projected: list[tuple[Any, float, float]] = []
        for det in detection_summary.detections:
            lat, lon = pixel_to_gps(
                pixel_x=det.center_xy[0],
                pixel_y=det.center_xy[1],
                image_width=img_w,
                image_height=img_h,
                telemetry=telemetry,
            )
            projected.append((det, lat, lon))

        # Greedy distance clustering into Incident Zones
        clusters: list[dict[str, Any]] = []
        for det, lat, lon in projected:
            assigned_cluster = None
            for cluster in clusters:
                dist_m = haversine_meters(
                    lat,
                    lon,
                    cluster["center_lat"],
                    cluster["center_lon"],
                )
                if dist_m <= cluster_radius_m:
                    assigned_cluster = cluster
                    break

            if assigned_cluster is None:
                zone_id = f"ZONE-{len(clusters) + 1:02d}"
                clusters.append(
                    {
                        "zone_id": zone_id,
                        "center_lat": lat,
                        "center_lon": lon,
                        "items": [(det, lat, lon)],
                    }
                )
            else:
                items = assigned_cluster["items"]
                items.append((det, lat, lon))
                assigned_cluster["center_lat"] = sum(p[1] for p in items) / len(items)
                assigned_cluster["center_lon"] = sum(p[2] for p in items) / len(items)

        geo_records: list[GeoDetectionRecord] = []
        incident_zones: list[IncidentZone] = []

        for cluster in clusters:
            zone_id = cluster["zone_id"]
            c_lat = float(cluster["center_lat"])
            c_lon = float(cluster["center_lon"])
            items = cluster["items"]

            cat_counts: Counter[str] = Counter()
            timestamps: list[tuple[float, str]] = []
            max_dist = 5.0

            for det, lat, lon in items:
                cat_counts[det.category] += 1
                timestamps.append((det.timestamp_sec, det.timestamp_label))
                dist_from_center = haversine_meters(c_lat, c_lon, lat, lon)
                if dist_from_center > max_dist:
                    max_dist = dist_from_center

                geo_records.append(
                    GeoDetectionRecord(
                        detection_id=det.detection_id,
                        zone_id=zone_id,
                        frame_index=det.frame_index,
                        timestamp_sec=det.timestamp_sec,
                        timestamp_label=det.timestamp_label,
                        class_name=det.class_name,
                        category=det.category,
                        confidence=det.confidence,
                        latitude=lat,
                        longitude=lon,
                        coord_source=telemetry.coord_source,
                        is_simulated_coord=telemetry.is_simulated,
                        center_x=det.center_xy[0],
                        center_y=det.center_xy[1],
                    )
                )

            timestamps.sort(key=lambda t: t[0])
            zone_score, zone_level = _zone_severity(
                base_score=damage_report.severity_score,
                people=cat_counts.get("person", 0),
                debris=cat_counts.get("debris", 0),
            )
            incident_zones.append(
                IncidentZone(
                    zone_id=zone_id,
                    center_lat=c_lat,
                    center_lon=c_lon,
                    radius_m=round(max_dist, 1),
                    total_objects=len(items),
                    people_count=cat_counts.get("person", 0),
                    vehicle_count=cat_counts.get("vehicle", 0),
                    building_count=cat_counts.get("building", 0),
                    debris_count=cat_counts.get("debris", 0),
                    first_timestamp=timestamps[0][1],
                    last_timestamp=timestamps[-1][1],
                    damage_level=zone_level,
                    severity_score=zone_score,
                    coord_source=telemetry.coord_source,
                    is_simulated_coord=telemetry.is_simulated,
                )
            )

        # Ensure the assessed scene still has a zone even when 0 detections occur
        if not incident_zones:
            incident_zones.append(
                IncidentZone(
                    zone_id="ZONE-01",
                    center_lat=telemetry.center_lat,
                    center_lon=telemetry.center_lon,
                    radius_m=15.0,
                    total_objects=0,
                    people_count=0,
                    vehicle_count=0,
                    building_count=0,
                    debris_count=0,
                    first_timestamp="00:00.00",
                    last_timestamp="00:00.00",
                    damage_level=damage_report.damage_level,
                    severity_score=damage_report.severity_score,
                    coord_source=telemetry.coord_source,
                    is_simulated_coord=telemetry.is_simulated,
                )
            )

        accuracy_report = evaluate_gcp_accuracy(
            gcps=gcps or [],
            image_width=img_w,
            image_height=img_h,
            telemetry=telemetry,
            target_error_m=10.0,
        )

        return SpatialReport(
            telemetry=telemetry,
            geo_records=geo_records,
            incident_zones=incident_zones,
            accuracy_report=accuracy_report,
        )
