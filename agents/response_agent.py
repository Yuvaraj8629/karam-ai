"""Agent 4: Emergency Response Planning Agent (priority, resources, routes, explainability)."""

from __future__ import annotations

from collections import Counter
from typing import Any

from agents.base import (
    DamageReport,
    DispatchRoute,
    IncidentZone,
    RescueAction,
    ResponsePlan,
    SpatialReport,
)
from core.geo_utils import haversine_meters

PRIORITY_ORDER = {"High": 0, "Medium": 1, "Low": 2}
ROAD_WINDING_FACTOR = 1.28
AVG_RESPONSE_SPEED_KMH = 35.0


def _score_zone_priority(zone: IncidentZone) -> tuple[str, float, list[str]]:
    """Compute transparent rescue priority (High/Medium/Low) and reasons."""
    factors: list[str] = []
    score = 0.0

    if zone.people_count > 0:
        human_pts = min(60.0, 40.0 + (zone.people_count - 1) * 8.0)
        score += human_pts
        factors.append(
            f"{zone.people_count} person(s) detected in zone (+{human_pts:.0f} priority pts)"
        )

    sev_pts = min(45.0, zone.severity_score * 0.45)
    score += sev_pts
    factors.append(
        f"Zone damage is {zone.damage_level} ({zone.severity_score:.1f}/100, +{sev_pts:.1f} pts)"
    )

    if zone.debris_count > 0:
        debris_pts = min(18.0, zone.debris_count * 6.0)
        score += debris_pts
        factors.append(
            f"{zone.debris_count} debris detection(s) may obstruct access (+{debris_pts:.0f} pts)"
        )

    if zone.vehicle_count > 0:
        veh_pts = min(10.0, zone.vehicle_count * 3.0)
        score += veh_pts
        factors.append(
            f"{zone.vehicle_count} vehicle(s) present (potential stranded occupants/blockage)"
        )

    score = min(100.0, round(score, 1))

    if (
        score >= 65.0
        or (zone.people_count >= 1 and zone.severity_score >= 50.0)
        or zone.damage_level == "Critical"
    ):
        priority = "High"
    elif (
        score >= 35.0
        or zone.people_count >= 1
        or zone.damage_level in {"Moderate", "Severe"}
    ):
        priority = "Medium"
    else:
        priority = "Low"

    return priority, score, factors


def _preferred_unit_types(zone: IncidentZone, priority: str) -> list[str]:
    """Return ordered list of preferred rescue unit types for a zone."""
    if zone.people_count > 0 and zone.damage_level in {"Severe", "Critical"}:
        return ["Search & Rescue", "Medical / Ambulance", "Fire & Heavy Rescue"]
    if zone.people_count > 0:
        return ["Medical / Ambulance", "Search & Rescue", "Fire & Heavy Rescue"]
    if zone.damage_level in {"Severe", "Critical"} or zone.debris_count > 0 or zone.vehicle_count > 0:
        return ["Fire & Heavy Rescue", "Search & Rescue", "Medical / Ambulance"]
    if priority == "High":
        return ["Search & Rescue", "Medical / Ambulance", "Fire & Heavy Rescue"]
    return ["Medical / Ambulance", "Fire & Heavy Rescue", "Search & Rescue"]


def _recommend_action_text(zone: IncidentZone, priority: str) -> str:
    """Generate clear operational action string based on zone priority and detections."""
    if priority == "High":
        if zone.people_count > 0:
            return "Immediate Search & Rescue + Medical evacuation dispatch; secure perimeter."
        return "Immediate heavy rescue and structural hazard sweep."
    if priority == "Medium":
        if zone.vehicle_count > 0 or zone.debris_count > 0:
            return "Dispatch rapid-assessment unit to clear access route and verify occupants."
        return "Schedule targeted ground reconnaissance and standby medical support."
    return "Maintain remote drone monitoring; assign to secondary sweep queue."


class EmergencyResponseAgent:
    """Agent 4: Assigns rescue priorities, allocates nearest bases, and plans routes."""

    def plan(
        self,
        spatial_report: SpatialReport,
        damage_report: DamageReport,
        bases: list[dict[str, Any]],
    ) -> ResponsePlan:
        """Create an explainable, prioritized rescue and dispatch plan."""
        # Track mutable unit inventory per base copy
        base_pool = [
            {
                **b,
                "remaining_units": int(b.get("available_units", 1)),
            }
            for b in bases
        ]

        # Score and rank all incident zones first
        scored_zones: list[tuple[IncidentZone, str, float, list[str]]] = []
        for zone in spatial_report.incident_zones:
            prio, score, factors = _score_zone_priority(zone)
            scored_zones.append((zone, prio, score, factors))

        scored_zones.sort(
            key=lambda item: (PRIORITY_ORDER[item[1]], -item[2], -item[0].people_count)
        )

        actions: list[RescueAction] = []
        routes: list[DispatchRoute] = []
        prio_counts: Counter[str] = Counter()

        for zone, prio, score, factors in scored_zones:
            prio_counts[prio] += 1
            preferred_types = _preferred_unit_types(zone, prio)

            selected_base: dict[str, Any] | None = None
            selected_dist_m = float("inf")

            # Try preferred unit types with available units first, then any base with units
            for target_type in [*preferred_types, "__ANY__"]:
                candidates = [
                    b
                    for b in base_pool
                    if b["remaining_units"] > 0
                    and (target_type == "__ANY__" or str(b.get("type", "")) == target_type)
                ]
                if candidates:
                    best = min(
                        candidates,
                        key=lambda b: haversine_meters(
                            float(b["latitude"]),
                            float(b["longitude"]),
                            zone.center_lat,
                            zone.center_lon,
                        ),
                    )
                    selected_base = best
                    selected_dist_m = haversine_meters(
                        float(best["latitude"]),
                        float(best["longitude"]),
                        zone.center_lat,
                        zone.center_lon,
                    )
                    break

            action_text = _recommend_action_text(zone, prio)
            zone_factors = list(factors)

            if selected_base is not None:
                selected_base["remaining_units"] -= 1
                straight_km = selected_dist_m / 1000.0
                est_road_km = straight_km * ROAD_WINDING_FACTOR
                eta_min = (est_road_km / AVG_RESPONSE_SPEED_KMH) * 60.0

                route = DispatchRoute(
                    zone_id=zone.zone_id,
                    priority=prio,
                    base_id=str(selected_base.get("base_id", "BASE")),
                    base_name=str(selected_base.get("name", "Rescue Base")),
                    base_type=str(selected_base.get("type", "Emergency Unit")),
                    base_lat=float(selected_base["latitude"]),
                    base_lon=float(selected_base["longitude"]),
                    target_lat=zone.center_lat,
                    target_lon=zone.center_lon,
                    straight_distance_km=straight_km,
                    estimated_road_km=est_road_km,
                    estimated_eta_min=eta_min,
                    units_assigned=1,
                    is_sample_base=bool(selected_base.get("is_sample", True)),
                )
                routes.append(route)
                zone_factors.append(
                    f"Assigned {route.base_type} from {route.base_name} "
                    f"({straight_km:.2f} km straight / ~{est_road_km:.2f} km est. road, ~{eta_min:.1f} min ETA)"
                )
                assigned_base_name = route.base_name
                assigned_unit_type = route.base_type
                eta_val: float | None = eta_min
            else:
                zone_factors.append(
                    "No spare units remaining in configured bases — escalate to regional mutual aid."
                )
                assigned_base_name = "Mutual Aid Required"
                assigned_unit_type = preferred_types[0]
                eta_val = None

            actions.append(
                RescueAction(
                    zone_id=zone.zone_id,
                    priority=prio,
                    priority_score=score,
                    damage_level=zone.damage_level,
                    severity_score=zone.severity_score,
                    people_count=zone.people_count,
                    vehicle_count=zone.vehicle_count,
                    building_count=zone.building_count,
                    recommended_action=action_text,
                    assigned_base=assigned_base_name,
                    assigned_unit_type=assigned_unit_type,
                    est_eta_min=eta_val,
                    explanation_factors=zone_factors,
                )
            )

        if prio_counts.get("High", 0) > 0:
            overall_priority = "High"
        elif prio_counts.get("Medium", 0) > 0:
            overall_priority = "Medium"
        else:
            overall_priority = "Low"

        executive_summary = (
            f"Overall mission priority: {overall_priority}. "
            f"Identified {len(actions)} incident zone(s): "
            f"{prio_counts.get('High', 0)} High, "
            f"{prio_counts.get('Medium', 0)} Medium, "
            f"{prio_counts.get('Low', 0)} Low. "
            f"Scene damage assessed as {damage_report.damage_level} ({damage_report.severity_score:.1f}/100); "
            f"dispatched {len(routes)} rescue route(s)."
        )

        notes = [
            f"Route distances use offline Haversine geometry with a {ROAD_WINDING_FACTOR:.2f}x road factor at {AVG_RESPONSE_SPEED_KMH:.0f} km/h average response speed.",
            "Sample rescue bases from data/resources.json are simulated coordinates unless replaced with real station data.",
        ]

        return ResponsePlan(
            overall_priority=overall_priority,
            actions=actions,
            routes=routes,
            priority_counts=dict(prio_counts),
            executive_summary=executive_summary,
            planning_notes=notes,
        )
