"""Georeferencing, EXIF GPS, Haversine distance, and accuracy audit helpers."""

from __future__ import annotations

import math
from io import BytesIO
from typing import Any

from PIL import Image

from agents.base import AccuracyReport, GCPPoint, TelemetryConfig

EARTH_RADIUS_M = 6_371_000.0
METERS_PER_DEG_LAT = 111_320.0
GPS_IFD_TAG = 0x8825


def _rational_to_float(value: Any) -> float:
    """Convert PIL IFDRational or (num, den) tuple into a Python float."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, tuple) and len(value) == 2:
        num, den = value
        return float(num) / float(den) if den else 0.0
    return float(value)


def _dms_to_decimal(dms: Any, ref: str) -> float:
    """Convert EXIF degrees-minutes-seconds sequence and hemisphere ref to decimal degrees."""
    deg = _rational_to_float(dms[0])
    minutes = _rational_to_float(dms[1])
    seconds = _rational_to_float(dms[2])
    decimal = deg + (minutes / 60.0) + (seconds / 3600.0)
    if str(ref).upper() in {"S", "W"}:
        decimal = -abs(decimal)
    return decimal


def extract_exif_gps(image_bytes: bytes) -> dict[str, float] | None:
    """Extract GPS latitude, longitude, and optional altitude from image EXIF tags.

    Returns None when no valid GPS metadata is embedded in the image.
    """
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            exif = img.getexif()
            if not exif:
                return None
            gps_ifd = exif.get_ifd(GPS_IFD_TAG)
            if not gps_ifd:
                return None

            lat_dms = gps_ifd.get(2)
            lat_ref = gps_ifd.get(1)
            lon_dms = gps_ifd.get(4)
            lon_ref = gps_ifd.get(3)
            if not (lat_dms and lat_ref and lon_dms and lon_ref):
                return None

            lat = _dms_to_decimal(lat_dms, str(lat_ref))
            lon = _dms_to_decimal(lon_dms, str(lon_ref))
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                return None

            result: dict[str, float] = {"latitude": lat, "longitude": lon}
            alt_raw = gps_ifd.get(6)
            if alt_raw is not None:
                alt_val = _rational_to_float(alt_raw)
                if alt_val > 1.0:
                    result["altitude_m"] = alt_val
            return result
    except Exception:
        return None


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in metres between two WGS84 points."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * (math.sin(dlambda / 2.0) ** 2)
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return EARTH_RADIUS_M * c


def compute_gsd_m_per_px(
    image_width: int,
    altitude_m: float,
    fov_deg: float,
) -> float:
    """Estimate Ground Sample Distance (metres per pixel) using nadir pinhole geometry."""
    safe_width = max(1, int(image_width))
    safe_alt = max(1.0, float(altitude_m))
    safe_fov = max(5.0, min(160.0, float(fov_deg)))
    ground_width_m = 2.0 * safe_alt * math.tan(math.radians(safe_fov / 2.0))
    return ground_width_m / float(safe_width)


def pixel_to_gps(
    pixel_x: float,
    pixel_y: float,
    image_width: int,
    image_height: int,
    telemetry: TelemetryConfig,
) -> tuple[float, float]:
    """Project an image pixel (x, y) to estimated (latitude, longitude)."""
    gsd = compute_gsd_m_per_px(
        image_width=image_width,
        altitude_m=telemetry.altitude_m,
        fov_deg=telemetry.fov_deg,
    )
    dx_px = float(pixel_x) - (float(image_width) / 2.0)
    dy_px = (float(image_height) / 2.0) - float(pixel_y)

    right_m = dx_px * gsd
    forward_m = dy_px * gsd

    theta = math.radians(telemetry.heading_deg)
    east_m = right_m * math.cos(theta) + forward_m * math.sin(theta)
    north_m = -right_m * math.sin(theta) + forward_m * math.cos(theta)

    cos_lat = max(1e-6, math.cos(math.radians(telemetry.center_lat)))
    est_lat = telemetry.center_lat + (north_m / METERS_PER_DEG_LAT)
    est_lon = telemetry.center_lon + (east_m / (METERS_PER_DEG_LAT * cos_lat))
    return est_lat, est_lon


def evaluate_gcp_accuracy(
    gcps: list[GCPPoint],
    image_width: int,
    image_height: int,
    telemetry: TelemetryConfig,
    target_error_m: float = 10.0,
) -> AccuracyReport:
    """Evaluate georeferencing positional error against known Ground Control Points.

    Never claims verified accuracy when no ground-truth GCPs are provided.
    """
    gsd = compute_gsd_m_per_px(
        image_width=image_width,
        altitude_m=telemetry.altitude_m,
        fov_deg=telemetry.fov_deg,
    )

    if not gcps:
        return AccuracyReport(
            status="UNVERIFIED",
            target_error_m=target_error_m,
            gsd_m_per_px=round(gsd, 4),
            total_gcps=0,
            mean_error_m=None,
            rmse_m=None,
            max_error_m=None,
            within_10m_count=0,
            meets_10m_target=None,
            gcp_errors=[],
            notes=[
                "Unverified: no ground-truth reference coordinates (GCPs) were provided for this upload.",
                "To evaluate the 10 m positional error target, provide verified Ground Control Points or load the labeled sample benchmark.",
            ],
        )

    errors_m: list[float] = []
    rows: list[dict[str, Any]] = []
    within_target = 0
    any_sample = any(p.is_sample for p in gcps)

    for gcp in gcps:
        pred_lat, pred_lon = pixel_to_gps(
            pixel_x=gcp.pixel_x,
            pixel_y=gcp.pixel_y,
            image_width=image_width,
            image_height=image_height,
            telemetry=telemetry,
        )
        err_m = haversine_meters(pred_lat, pred_lon, gcp.true_lat, gcp.true_lon)
        errors_m.append(err_m)
        if err_m <= target_error_m:
            within_target += 1
        rows.append(
            {
                "gcp_label": gcp.label,
                "pred_lat": round(pred_lat, 6),
                "pred_lon": round(pred_lon, 6),
                "true_lat": round(gcp.true_lat, 6),
                "true_lon": round(gcp.true_lon, 6),
                "error_m": round(err_m, 2),
                "within_10m": err_m <= target_error_m,
                "is_sample_gcp": gcp.is_sample,
            }
        )

    mean_err = sum(errors_m) / len(errors_m)
    rmse_err = math.sqrt(sum(e * e for e in errors_m) / len(errors_m))
    max_err = max(errors_m)
    meets_target = mean_err <= target_error_m

    status = "VERIFIED_SAMPLE_BENCHMARK" if any_sample else "VERIFIED"
    notes = [
        f"Measured across {len(gcps)} Ground Control Point(s) using Haversine distance.",
    ]
    if any_sample:
        notes.append(
            "Note: This audit uses labeled SAMPLE benchmark GCPs for demonstration, not real field-surveyed coordinates."
        )

    return AccuracyReport(
        status=status,
        target_error_m=target_error_m,
        gsd_m_per_px=round(gsd, 4),
        total_gcps=len(gcps),
        mean_error_m=round(mean_err, 2),
        rmse_m=round(rmse_err, 2),
        max_error_m=round(max_err, 2),
        within_10m_count=within_target,
        meets_10m_target=meets_target,
        gcp_errors=rows,
        notes=notes,
    )
