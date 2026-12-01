"""Interactive Folium disaster map builder for KARAM AI."""

from __future__ import annotations

from html import escape
from typing import Any

import folium

from agents.base import ResponsePlan, SpatialReport

DAMAGE_COLORS: dict[str, str] = {
    "Critical": "#b91c1c",  # Dark red
    "Severe": "#ef4444",    # Red
    "Moderate": "#f97316",  # Orange
    "Minimal": "#16a34a",   # Green
}

PRIORITY_ROUTE_COLORS: dict[str, str] = {
    "High": "#dc2626",
    "Medium": "#ea580c",
    "Low": "#2563eb",
}

CATEGORY_MARKER_COLORS: dict[str, str] = {
    "person": "#e11d48",
    "vehicle": "#0284c7",
    "building": "#d97706",
    "debris": "#9333ea",
    "other": "#4b5563",
}


def build_disaster_map(
    spatial_report: SpatialReport,
    sample_bases: list[dict[str, Any]] | None = None,
    response_plan: ResponsePlan | None = None,
    zoom_start: int = 17,
    fit_to_all: bool = True,
) -> folium.Map:
    """Build an interactive Folium map of zones, detections, bases, and dispatch routes."""
    center_lat = spatial_report.telemetry.center_lat
    center_lon = spatial_report.telemetry.center_lon
    all_points: list[list[float]] = [[center_lat, center_lon]]
    actions_by_zone = (
        {a.zone_id: a for a in response_plan.actions}
        if response_plan is not None
        else {}
    )

    fmap = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom_start,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    # Optional satellite imagery layer (requires internet when toggled in browser)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Satellite Imagery (Online)",
        overlay=False,
        control=True,
        show=False,
    ).add_to(fmap)

    # Drone / Camera scene center marker
    coord_tag = "SIMULATED" if spatial_report.telemetry.is_simulated else "TELEMETRY"
    folium.Marker(
        location=[center_lat, center_lon],
        tooltip=f"Scene Center ({coord_tag})",
        popup=folium.Popup(
            f"<b>Scene Center</b><br>"
            f"Lat/Lon: {center_lat:.6f}, {center_lon:.6f}<br>"
            f"Altitude: {spatial_report.telemetry.altitude_m:.1f} m<br>"
            f"Source: {escape(spatial_report.telemetry.coord_source)}",
            max_width=280,
        ),
        icon=folium.Icon(color="darkblue", icon="camera", prefix="fa"),
    ).add_to(fmap)

    # Layer 1: Incident Zones
    zones_group = folium.FeatureGroup(name="Incident Zones (Damage Severity)", show=True)
    for zone in spatial_report.incident_zones:
        all_points.append([zone.center_lat, zone.center_lon])
        color = DAMAGE_COLORS.get(zone.damage_level, "#f97316")
        action = actions_by_zone.get(zone.zone_id)
        prio_line = (
            f"<b>Rescue Priority: {escape(action.priority)}</b><br>"
            if action is not None
            else ""
        )
        popup_html = (
            f"<b>{escape(zone.zone_id)} — {escape(zone.damage_level)}</b><br>"
            f"{prio_line}"
            f"Severity score: {zone.severity_score:.1f}/100<br>"
            f"Objects: {zone.total_objects} "
            f"(People: {zone.people_count}, Vehicles: {zone.vehicle_count}, "
            f"Buildings: {zone.building_count}, Debris: {zone.debris_count})<br>"
            f"Time window: {escape(zone.first_timestamp)} - {escape(zone.last_timestamp)}<br>"
            f"<small>{escape(zone.coord_source)}</small>"
        )
        folium.Circle(
            location=[zone.center_lat, zone.center_lon],
            radius=max(10.0, zone.radius_m),
            color=color,
            weight=2,
            fill=True,
            fill_color=color,
            fill_opacity=0.28,
            tooltip=f"{zone.zone_id}: {zone.damage_level} ({zone.total_objects} objects)",
            popup=folium.Popup(popup_html, max_width=300),
        ).add_to(zones_group)
    zones_group.add_to(fmap)

    # Layer 2: Individual Georeferenced Detections
    det_group = folium.FeatureGroup(name="Georeferenced Detections", show=True)
    for rec in spatial_report.geo_records:
        all_points.append([rec.latitude, rec.longitude])
        marker_color = CATEGORY_MARKER_COLORS.get(rec.category, "#4b5563")
        popup_html = (
            f"<b>#{rec.detection_id} {escape(rec.class_name)}</b> ({escape(rec.category)})<br>"
            f"Confidence: {rec.confidence:.2f}<br>"
            f"Zone: {escape(rec.zone_id)} | Time: {escape(rec.timestamp_label)}<br>"
            f"Coords: {rec.latitude:.6f}, {rec.longitude:.6f}<br>"
            f"<small>{escape(rec.coord_source)}</small>"
        )
        folium.CircleMarker(
            location=[rec.latitude, rec.longitude],
            radius=5,
            color=marker_color,
            fill=True,
            fill_color=marker_color,
            fill_opacity=0.85,
            tooltip=f"{rec.class_name} ({rec.confidence:.2f}) @ {rec.timestamp_label}",
            popup=folium.Popup(popup_html, max_width=280),
        ).add_to(det_group)
    det_group.add_to(fmap)

    # Layer 3: Sample Rescue Bases
    if sample_bases:
        bases_group = folium.FeatureGroup(name="Sample Rescue Bases", show=True)
        for base in sample_bases:
            b_lat = float(base["latitude"])
            b_lon = float(base["longitude"])
            all_points.append([b_lat, b_lon])
            popup_html = (
                f"<b>[SAMPLE] {escape(str(base['name']))}</b><br>"
                f"Type: {escape(str(base['type']))}<br>"
                f"Units available: {int(base.get('available_units', 0))}"
            )
            folium.Marker(
                location=[b_lat, b_lon],
                tooltip=f"[Sample Base] {base['name']}",
                popup=folium.Popup(popup_html, max_width=260),
                icon=folium.Icon(color="green", icon="plus-sign"),
            ).add_to(bases_group)
        bases_group.add_to(fmap)

    # Layer 4: Emergency Dispatch Routes (Phase 4)
    if response_plan is not None and response_plan.routes:
        routes_group = folium.FeatureGroup(name="Emergency Dispatch Routes", show=True)
        for route in response_plan.routes:
            start_pt = [route.base_lat, route.base_lon]
            end_pt = [route.target_lat, route.target_lon]
            all_points.extend([start_pt, end_pt])
            r_color = PRIORITY_ROUTE_COLORS.get(route.priority, "#2563eb")
            folium.PolyLine(
                locations=[start_pt, end_pt],
                color=r_color,
                weight=4,
                opacity=0.85,
                dash_array="8 6",
                tooltip=(
                    f"[{route.priority}] {route.base_name} -> {route.zone_id} "
                    f"(~{route.estimated_road_km:.2f} km, ~{route.estimated_eta_min:.1f} min)"
                ),
                popup=folium.Popup(
                    f"<b>Dispatch Route to {escape(route.zone_id)}</b><br>"
                    f"Priority: <b>{escape(route.priority)}</b><br>"
                    f"Base: {escape(route.base_name)} ({escape(route.base_type)})<br>"
                    f"Straight distance: {route.straight_distance_km:.2f} km<br>"
                    f"Est. road distance: {route.estimated_road_km:.2f} km<br>"
                    f"Est. ETA: {route.estimated_eta_min:.1f} min",
                    max_width=300,
                ),
            ).add_to(routes_group)
        routes_group.add_to(fmap)

    # Layer 5: GCP Error Vectors (when benchmark / GCPs were evaluated)
    acc = spatial_report.accuracy_report
    if acc is not None and acc.gcp_errors:
        gcp_group = folium.FeatureGroup(name="GCP Accuracy Audit Points", show=True)
        for row in acc.gcp_errors:
            true_pt = [row["true_lat"], row["true_lon"]]
            pred_pt = [row["pred_lat"], row["pred_lon"]]
            folium.CircleMarker(
                location=true_pt,
                radius=6,
                color="#15803d",
                fill=True,
                fill_color="#22c55e",
                fill_opacity=0.9,
                tooltip=f"True GCP: {row['gcp_label']}",
            ).add_to(gcp_group)
            folium.CircleMarker(
                location=pred_pt,
                radius=5,
                color="#7c3aed",
                fill=True,
                fill_color="#a855f7",
                fill_opacity=0.9,
                tooltip=f"Projected: {row['gcp_label']} (err {row['error_m']:.2f} m)",
            ).add_to(gcp_group)
            folium.PolyLine(
                locations=[true_pt, pred_pt],
                color="#7c3aed",
                weight=2,
                dash_array="4",
                tooltip=f"Error: {row['error_m']:.2f} m",
            ).add_to(gcp_group)
        gcp_group.add_to(fmap)

    if fit_to_all and len(all_points) >= 2:
        lats = [pt[0] for pt in all_points]
        lons = [pt[1] for pt in all_points]
        if max(lats) - min(lats) > 1e-6 or max(lons) - min(lons) > 1e-6:
            fmap.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]], padding=(40, 40))

    folium.LayerControl(collapsed=True).add_to(fmap)
    return fmap
