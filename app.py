"""KARAM AI — Phase 4 Application (All 4 Agents + Routing + Exports).

Agentic AI-Powered Disaster Assessment and Emergency Response System.
Phase 4 adds:
- Agent 4 (Emergency Response Planning Agent): High/Medium/Low priorities,
  explainable recommendations, nearest-unit dispatch & offline route planning
- 4-Agent Orchestrator with live execution trace
- CSV, GeoJSON (detections, zones, routes), and SQLite mission history exports.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import platform
import sqlite3
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from agents.base import (
    DamageReport,
    DetectionSummary,
    GCPPoint,
    MissionResult,
    ResponsePlan,
    SpatialReport,
    TelemetryConfig,
)
from agents.detection_agent import (
    DEFAULT_WORLD_CLASSES,
    DetectionAgent,
    load_yolo_model,
)
from core.demo_utils import build_sample_demo_mission
from core.exporter import (
    detections_to_csv_bytes,
    load_mission_history,
    mission_to_geojson_bytes,
    response_plan_to_csv_bytes,
    save_mission_to_sqlite,
)
from core.geo_utils import evaluate_gcp_accuracy, extract_exif_gps
from core.map_utils import build_disaster_map
from core.orchestrator import run_post_detection_pipeline
from core.video_utils import get_video_metadata, load_image_bgr

APP_ROOT = Path(__file__).resolve().parent
RESOURCES_PATH = APP_ROOT / "data" / "resources.json"
SAMPLE_GCP_PATH = APP_ROOT / "data" / "samples" / "sample_gcp_benchmark.json"
DB_PATH = APP_ROOT / "data" / "karam.db"
OUTPUTS_DIR = APP_ROOT / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="KARAM AI | Disaster Assessment & Emergency Response",
    page_icon=":material/satellite_alt:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def init_session_state() -> None:
    """Initialize Streamlit session state keys once."""
    defaults = {
        "image_detection_summary": None,
        "image_original_rgb": None,
        "image_exif_gps": None,
        "video_detection_summary": None,
        "active_detection_summary": None,
        "active_damage_report": None,
        "active_spatial_report": None,
        "active_response_plan": None,
        "active_mission_result": None,
        "benchmark_accuracy_report": None,
        "benchmark_spatial_report": None,
        "telemetry_lat": 13.082700,
        "telemetry_lon": 80.270700,
        "telemetry_alt": 80.0,
        "telemetry_fov": 78.0,
        "telemetry_heading": 0.0,
        "telemetry_source_mode": "Sample simulated coordinates",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_resource(max_entries=2)
def get_cached_model(
    model_choice: str,
    target_classes: tuple[str, ...],
) -> tuple[object, str, str]:
    """Load and cache the YOLO / YOLO-World model across reruns."""
    return load_yolo_model(
        model_choice=model_choice,
        target_classes=list(target_classes),
        weights_dir=APP_ROOT,
    )


def check_package(
    import_name: str, display_name: str, dist_name: str | None = None
) -> dict[str, str | bool]:
    """Check whether a Python package is installed without importing heavy ML modules."""
    if importlib.util.find_spec(import_name) is None:
        return {"name": display_name, "installed": False, "version": "missing"}
    pkg_name = dist_name or import_name
    try:
        version = importlib.metadata.version(pkg_name)
    except importlib.metadata.PackageNotFoundError:
        version = "installed"
    return {"name": display_name, "installed": True, "version": version}


@st.cache_data(max_entries=4)
def load_sample_resources() -> dict:
    """Load sample emergency response bases from data/resources.json."""
    if not RESOURCES_PATH.exists():
        return {"metadata": {}, "bases": []}
    with RESOURCES_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(max_entries=4)
def load_sample_gcp_benchmark() -> dict:
    """Load the labeled sample GCP benchmark dataset."""
    if not SAMPLE_GCP_PATH.exists():
        return {}
    with SAMPLE_GCP_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_telemetry_from_cfg(cfg: dict[str, object]) -> TelemetryConfig:
    """Create TelemetryConfig from sidebar inputs and detected EXIF status."""
    source_mode = str(cfg["telemetry_source_mode"])
    if source_mode == "EXIF GPS (auto-detected)":
        coord_source = "EXIF GPS + GSD projection"
        is_sim = False
    elif source_mode == "Manual user telemetry":
        coord_source = "User telemetry + GSD projection"
        is_sim = False
    else:
        coord_source = "SIMULATED SAMPLE TELEMETRY + GSD projection"
        is_sim = True

    return TelemetryConfig(
        center_lat=float(cfg["center_lat"]),
        center_lon=float(cfg["center_lon"]),
        altitude_m=float(cfg["altitude_m"]),
        fov_deg=float(cfg["fov_deg"]),
        heading_deg=float(cfg["heading_deg"]),
        coord_source=coord_source,
        is_simulated=is_sim,
    )


def execute_agents_2_to_4(
    detection_summary: DetectionSummary,
    telemetry: TelemetryConfig,
    image_bgr: np.ndarray | None = None,
    video_path: str | Path | None = None,
    gcps: list[GCPPoint] | None = None,
    existing_damage_report: DamageReport | None = None,
) -> MissionResult:
    """Run Agents 2 -> 3 -> 4 via orchestrator and log mission to SQLite."""
    bases = load_sample_resources().get("bases", [])
    mission = run_post_detection_pipeline(
        detection_summary=detection_summary,
        telemetry=telemetry,
        bases=bases,
        image_bgr=image_bgr,
        video_path=video_path,
        gcps=gcps,
        existing_damage_report=existing_damage_report,
    )
    save_mission_to_sqlite(mission, DB_PATH)
    return mission


def render_detection_metrics(summary: DetectionSummary) -> None:
    """Display summary metrics for a completed detection run."""
    counts = summary.category_counts
    total_count = len(summary.detections)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total detections", total_count)
    m2.metric("People", counts.get("person", 0))
    m3.metric("Vehicles", counts.get("vehicle", 0))
    m4.metric("Buildings", counts.get("building", 0))
    m5.metric("Debris / other", counts.get("debris", 0) + counts.get("other", 0))

    st.caption(
        f"Model: `{summary.model_used}` | Device: `{summary.device_used}` | "
        f"Frames processed: `{summary.frames_processed}` | "
        f"Inference time: `{summary.processing_seconds:.2f}s`"
    )


def render_detection_table(summary: DetectionSummary, table_key: str) -> None:
    """Display interactive detection records table with category filtering."""
    records = summary.to_records_dicts()
    if not records:
        st.info(
            "No objects passed the current confidence threshold. "
            "Try lowering the confidence slider in the sidebar or switching models.",
            icon=":material/info:",
        )
        return

    df = pd.DataFrame(records)
    categories = sorted(df["category"].unique().tolist())
    selected_categories = st.pills(
        "Filter by category",
        options=categories,
        default=categories,
        selection_mode="multi",
        key=f"{table_key}_category_filter",
    )
    if selected_categories:
        df = df[df["category"].isin(selected_categories)]

    st.dataframe(
        df,
        alt="Detected objects with class names, confidence scores, bounding boxes, and timestamps",
        hide_index=True,
        column_config={
            "confidence": st.column_config.NumberColumn("Confidence", format="%.2f"),
            "timestamp_sec": st.column_config.NumberColumn("Time (s)", format="%.2f"),
        },
    )


def load_detector_or_show_error(
    model_choice: str,
    target_classes: tuple[str, ...],
) -> DetectionAgent | None:
    """Load the cached model and return a DetectionAgent, or display helpful setup guidance."""
    try:
        with st.spinner("Loading YOLO model (first run may download weights once)..."):
            model, model_label, device_label = get_cached_model(
                model_choice=model_choice,
                target_classes=target_classes,
            )
        return DetectionAgent(
            model=model,
            model_label=model_label,
            device_label=device_label,
        )
    except Exception as exc:  # noqa: BLE001
        err_text = str(exc)
        st.error(
            f"Could not initialize `{model_choice}`: {err_text}",
            icon=":material/error:",
        )
        if "clip" in err_text.lower() or model_choice == "yolo_world":
            st.info(
                "YOLO-World requires `clip` installed once while online:\n\n"
                "```powershell\n"
                "pip install git+https://github.com/ultralytics/CLIP.git\n"
                "```\n\n"
                "Or switch the sidebar model selector to **YOLOv8n (Fast COCO)**.",
                icon=":material/lightbulb:",
            )
        return None


def render_image_detection_panel(cfg: dict[str, object]) -> None:
    """Render Image Upload & Agents 1-3 workflow."""
    uploaded_image = st.file_uploader(
        "Upload a disaster photo (JPG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        key="image_uploader",
    )

    if uploaded_image is None:
        summary: DetectionSummary | None = st.session_state.get("image_detection_summary")
        if (
            summary is not None
            and summary.source_name == "SIMULATED_SAMPLE_DISASTER_SCENE.png"
            and st.session_state.get("image_original_rgb") is not None
        ):
            st.warning(
                "Showing **SIMULATED SAMPLE DEMO SCENARIO** (pre-labeled sample detections, "
                "simulated coordinates, and sample benchmark GCPs). Upload your own photo above "
                "to run live YOLO inference.",
                title="Sample demo mode active",
                icon=":material/science:",
            )
            render_detection_metrics(summary)
            col_orig, col_ann = st.columns(2)
            with col_orig:
                st.image(
                    st.session_state["image_original_rgb"],
                    caption="Simulated sample scene (input)",
                    alt="Simulated sample disaster aerial scene for demonstration",
                    width="stretch",
                )
            with col_ann:
                st.image(
                    summary.annotated_image_rgb,
                    caption="Sample annotated detections",
                    alt="Simulated sample scene annotated with detection bounding boxes",
                    width="stretch",
                )
            st.markdown("#### Detected objects (sample demo)")
            render_detection_table(summary, table_key="sample_demo_results")
        else:
            st.info(
                "Upload an image to run Agents 1–4, or click **Load Sample Disaster Demo** above "
                "for an instant 4-agent walkthrough.",
                icon=":material/upload_file:",
            )
        return

    image_bytes = uploaded_image.getvalue()
    exif_gps = extract_exif_gps(image_bytes)
    if exif_gps is not None:
        st.success(
            f"EXIF GPS found in image: `{exif_gps['latitude']:.6f}, {exif_gps['longitude']:.6f}`",
            icon=":material/my_location:",
        )
        st.session_state["image_exif_gps"] = exif_gps
    else:
        st.session_state["image_exif_gps"] = None

    image_bgr = load_image_bgr(image_bytes, max_width=int(cfg["max_width"]))
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    action_col, info_col = st.columns([1, 3], vertical_alignment="center")
    with action_col:
        run_clicked = st.button(
            "Run image analysis (Agents 1–4)",
            type="primary",
            icon=":material/search:",
            width="stretch",
            key="run_image_detection_btn",
        )
    with info_col:
        h, w = image_bgr.shape[:2]
        st.caption(
            f"File: `{uploaded_image.name}` | Processing resolution: `{w} x {h}` px"
        )

    if run_clicked:
        agent = load_detector_or_show_error(
            str(cfg["model_choice"]),
            cfg["target_classes"],  # type: ignore[arg-type]
        )
        if agent is not None:
            with st.spinner("Running Agents 1–4 (Detection, Damage, Spatial, Response)..."):
                summary = agent.analyze_image(
                    image_bgr=image_bgr,
                    source_name=uploaded_image.name,
                    conf_threshold=float(cfg["conf_threshold"]),
                    imgsz=int(cfg["imgsz"]),
                )
                telemetry = build_telemetry_from_cfg(cfg)
                if exif_gps is not None and telemetry.is_simulated:
                    telemetry = TelemetryConfig(
                        center_lat=exif_gps["latitude"],
                        center_lon=exif_gps["longitude"],
                        altitude_m=float(exif_gps.get("altitude_m", cfg["altitude_m"])),
                        fov_deg=float(cfg["fov_deg"]),
                        heading_deg=float(cfg["heading_deg"]),
                        coord_source="EXIF GPS + GSD projection",
                        is_simulated=False,
                    )
                mission = execute_agents_2_to_4(
                    detection_summary=summary,
                    telemetry=telemetry,
                    image_bgr=image_bgr,
                )

            st.session_state["image_original_rgb"] = image_rgb
            st.session_state["image_detection_summary"] = summary
            st.session_state["active_detection_summary"] = summary
            st.session_state["active_damage_report"] = mission.damage_report
            st.session_state["active_spatial_report"] = mission.spatial_report
            st.session_state["active_response_plan"] = mission.response_plan
            st.session_state["active_mission_result"] = mission

    summary: DetectionSummary | None = st.session_state.get("image_detection_summary")
    if summary is not None and summary.source_name == uploaded_image.name:
        render_detection_metrics(summary)
        col_orig, col_ann = st.columns(2)
        with col_orig:
            st.image(
                st.session_state["image_original_rgb"],
                caption="Original uploaded image",
                alt="Original disaster image uploaded by the user",
                width="stretch",
            )
        with col_ann:
            st.image(
                summary.annotated_image_rgb,
                caption="Annotated detections (bounding boxes, classes, confidence)",
                alt="Disaster image annotated with YOLO detection bounding boxes and confidence scores",
                width="stretch",
            )

        st.markdown("#### Detected objects")
        render_detection_table(summary, table_key="image_results")
    else:
        st.image(
            image_rgb,
            caption="Image preview (click 'Run image analysis (Agents 1–3)' above)",
            alt="Preview of uploaded image ready for object detection",
            width="content",
        )


def render_video_detection_panel(cfg: dict[str, object]) -> None:
    """Render Video Upload & Agents 1-3 workflow."""
    uploaded_video = st.file_uploader(
        "Upload a drone or street disaster video (MP4, AVI, MOV, MKV)",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_uploader",
    )

    if uploaded_video is None:
        st.info(
            "Upload a short video clip to sample frames, draw bounding boxes with timestamps, "
            "assess damage, and map detections.",
            icon=":material/videocam:",
        )
        return

    run_clicked = st.button(
        "Run video analysis (Agents 1–4)",
        type="primary",
        icon=":material/movie_filter:",
        width="content",
        key="run_video_detection_btn",
    )

    if run_clicked:
        agent = load_detector_or_show_error(
            str(cfg["model_choice"]),
            cfg["target_classes"],  # type: ignore[arg-type]
        )
        if agent is not None:
            suffix = Path(uploaded_video.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
                tmp_in.write(uploaded_video.getvalue())
                tmp_in_path = Path(tmp_in.name)

            safe_stem = "".join(
                ch if ch.isalnum() or ch in ("-", "_") else "_"
                for ch in Path(uploaded_video.name).stem
            )
            out_video_path = OUTPUTS_DIR / f"{safe_stem}_annotated.mp4"

            progress_bar = st.progress(0, text="Inspecting video metadata...")

            def update_progress(done: int, total: int) -> None:
                ratio = min(1.0, done / max(1, total))
                progress_bar.progress(
                    ratio,
                    text=f"Detecting objects on sampled frame {done} of {total}...",
                )

            try:
                meta = get_video_metadata(tmp_in_path)
                st.caption(
                    f"Source video: `{meta['width']}x{meta['height']}` @ "
                    f"`{meta['fps']:.1f} FPS` | Total frames: `{meta['total_frames']}` | "
                    f"Duration: `{meta['duration_sec']:.1f}s`"
                )
                summary = agent.analyze_video(
                    video_path=tmp_in_path,
                    output_path=out_video_path,
                    source_name=uploaded_video.name,
                    conf_threshold=float(cfg["conf_threshold"]),
                    frame_stride=int(cfg["frame_stride"]),
                    max_frames_to_process=int(cfg["max_frames"]),
                    max_width=int(cfg["max_width"]),
                    imgsz=int(cfg["imgsz"]),
                    progress_callback=update_progress,
                )
                progress_bar.progress(1.0, text="Running Damage, Spatial & Response Agents...")
                telemetry = build_telemetry_from_cfg(cfg)
                mission = execute_agents_2_to_4(
                    detection_summary=summary,
                    telemetry=telemetry,
                    video_path=tmp_in_path,
                )
                progress_bar.progress(1.0, text="Video analysis complete.")
                st.session_state["video_detection_summary"] = summary
                st.session_state["active_detection_summary"] = summary
                st.session_state["active_damage_report"] = mission.damage_report
                st.session_state["active_spatial_report"] = mission.spatial_report
                st.session_state["active_response_plan"] = mission.response_plan
                st.session_state["active_mission_result"] = mission
            finally:
                tmp_in_path.unlink(missing_ok=True)

    summary: DetectionSummary | None = st.session_state.get("video_detection_summary")
    if summary is not None and summary.source_name == uploaded_video.name:
        render_detection_metrics(summary)
        for note in summary.notes:
            st.caption(f"• {note}")

        if summary.annotated_video_path and Path(summary.annotated_video_path).exists():
            st.video(
                summary.annotated_video_path,
                alt="Annotated disaster video showing bounding boxes, classes, and frame timestamps",
            )
            with Path(summary.annotated_video_path).open("rb") as vf:
                st.download_button(
                    "Download annotated MP4",
                    data=vf.read(),
                    file_name=Path(summary.annotated_video_path).name,
                    mime="video/mp4",
                    icon=":material/download:",
                    width="content",
                )

        st.markdown("#### Timestamped video detections")
        render_detection_table(summary, table_key="video_results")


def render_folium_map(
    spatial_report: SpatialReport,
    response_plan: ResponsePlan | None = None,
) -> None:
    """Render the interactive Folium map at full container width with framing control."""
    framing = st.segmented_control(
        "Map framing",
        options=["Fit all zones & bases", "Zoom to scene center"],
        default="Fit all zones & bases",
        key="map_framing_selector",
    )
    fit_to_all = framing != "Zoom to scene center"
    bases = load_sample_resources().get("bases", [])
    disaster_map = build_disaster_map(
        spatial_report,
        sample_bases=bases,
        response_plan=response_plan,
        fit_to_all=fit_to_all,
    )
    st.iframe(
        disaster_map.get_root().render(),
        width="stretch",
        height=540,
        alt="Interactive disaster map showing incident zones, detections, dispatch routes, and sample rescue bases",
    )


def render_damage_and_map_tab(cfg: dict[str, object]) -> None:
    """Render Agent 2 (Damage Assessment) and Agent 3 (Interactive Map & Geo Records)."""
    damage_report: DamageReport | None = st.session_state.get("active_damage_report")
    spatial_report: SpatialReport | None = st.session_state.get("active_spatial_report")
    active_summary: DetectionSummary | None = st.session_state.get("active_detection_summary")
    response_plan: ResponsePlan | None = st.session_state.get("active_response_plan")

    if damage_report is None or spatial_report is None or active_summary is None:
        st.info(
            "No image or video has been analyzed yet. Showing the baseline map with "
            "Scene Center and Sample Rescue Bases—go to **Detection Agent** and run an "
            "analysis to plot disaster detections, severity zones, and dispatch routes.",
            icon=":material/map:",
        )
        baseline_tel = build_telemetry_from_cfg(cfg)
        baseline_spatial = SpatialReport(telemetry=baseline_tel)
        render_folium_map(baseline_spatial)
        return

    if spatial_report.telemetry.is_simulated:
        st.warning(
            f"Coordinates shown on the map use **{spatial_report.telemetry.coord_source}** "
            f"(no embedded GPS telemetry detected in upload). Update telemetry in the sidebar "
            "if you know the real drone coordinates.",
            title="Simulated sample coordinates active",
            icon=":material/warning:",
        )
    else:
        st.success(
            f"Coordinate source: **{spatial_report.telemetry.coord_source}**",
            icon=":material/gps_fixed:",
        )

    if st.button(
        "Update map & dispatch plan with current sidebar telemetry",
        icon=":material/refresh:",
        width="content",
        key="reproject_spatial_btn",
    ):
        updated_telemetry = build_telemetry_from_cfg(cfg)
        mission = execute_agents_2_to_4(
            detection_summary=active_summary,
            telemetry=updated_telemetry,
            existing_damage_report=damage_report,
        )
        st.session_state["active_spatial_report"] = mission.spatial_report
        st.session_state["active_response_plan"] = mission.response_plan
        st.session_state["active_mission_result"] = mission
        spatial_report = mission.spatial_report
        response_plan = mission.response_plan

    st.subheader("Agent 2 — Damage & severity assessment")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Damage level", damage_report.damage_level)
    c2.metric("Severity score", f"{damage_report.severity_score:.1f} / 100")
    c3.metric("Edge fragmentation", f"{damage_report.edge_fragmentation_index:.2f}")
    c4.metric("Flood cue ratio", f"{damage_report.flood_water_ratio * 100:.1f}%")
    c5.metric("Smoke / fire cues", f"{(damage_report.smoke_haze_ratio + damage_report.fire_heat_ratio) * 100:.1f}%")

    st.caption(f"Assessment method: {damage_report.assessment_method}")
    with st.container(border=True):
        st.markdown("**Explainable severity factors:**")
        for reason in damage_report.reasons:
            st.write(f"- {reason}")

    st.divider()
    st.subheader("Agent 3 — Interactive disaster map")
    render_folium_map(spatial_report, response_plan=response_plan)

    col_zones, col_geo = st.columns(2)
    with col_zones:
        st.markdown("#### Incident zones")
        zone_rows = [z.to_dict() for z in spatial_report.incident_zones]
        st.dataframe(
            pd.DataFrame(zone_rows),
            alt="Clustered incident zones with severity scores and object counts",
            hide_index=True,
        )
    with col_geo:
        st.markdown("#### Geospatial detection records")
        geo_rows = [g.to_dict() for g in spatial_report.geo_records]
        if geo_rows:
            st.dataframe(
                pd.DataFrame(geo_rows),
                alt="Georeferenced detection records with coordinates and timestamps",
                hide_index=True,
            )
        else:
            st.info("No individual object boxes were detected; scene center zone is mapped.")


def render_accuracy_audit_tab() -> None:
    """Render honest 10-metre georeferencing accuracy audit panel."""
    st.subheader("Georeferencing accuracy evaluation (10 m target)")
    st.write(
        "KARAM AI targets a mean positional error of $\\le 10\\text{ m}$ when projecting pixel "
        "detections to geographic coordinates. **Unverified uploads never claim verified accuracy.**"
    )

    spatial_report: SpatialReport | None = st.session_state.get("active_spatial_report")
    if spatial_report is not None and spatial_report.accuracy_report is not None:
        acc = spatial_report.accuracy_report
        st.markdown("#### Current uploaded media audit")
        if acc.status == "UNVERIFIED":
            st.warning(
                "Status: **UNVERIFIED** — No ground-truth Ground Control Points (GCPs) were provided "
                "for the current upload, so positional error cannot be claimed.",
                icon=":material/help:",
            )
        elif acc.status == "VERIFIED_SAMPLE_BENCHMARK" and acc.mean_error_m is not None:
            st.info(
                f"Active sample demo evaluated against 5 simulated benchmark GCPs: "
                f"Mean error **{acc.mean_error_m:.2f} m** (Target: <= 10 m).",
                icon=":material/science:",
            )
        for note in acc.notes:
            st.caption(f"• {note}")
        st.caption(f"Estimated Ground Sample Distance (GSD): `{acc.gsd_m_per_px:.4f} m/pixel`")

    st.divider()
    st.markdown("#### Verify with Ground Control Points (GCPs)")
    col_sample, col_upload = st.columns(2)

    with col_sample:
        st.markdown("**Option 1: Test with labeled sample benchmark**")
        st.caption(
            "Runs pixel-to-GPS math against 5 simulated sample GCPs in `data/samples/sample_gcp_benchmark.json`."
        )
        if st.button(
            "Run sample GCP accuracy benchmark",
            type="primary",
            icon=":material/analytics:",
            width="content",
            key="run_sample_gcp_btn",
        ):
            bench = load_sample_gcp_benchmark()
            if bench:
                t_raw = bench["telemetry"]
                bench_tel = TelemetryConfig(
                    center_lat=float(t_raw["center_lat"]),
                    center_lon=float(t_raw["center_lon"]),
                    altitude_m=float(t_raw["altitude_m"]),
                    fov_deg=float(t_raw["fov_deg"]),
                    heading_deg=float(t_raw["heading_deg"]),
                    coord_source="SIMULATED SAMPLE BENCHMARK + GSD projection",
                    is_simulated=True,
                )
                gcps = [
                    GCPPoint(
                        label=item["label"],
                        pixel_x=float(item["pixel_x"]),
                        pixel_y=float(item["pixel_y"]),
                        true_lat=float(item["true_lat"]),
                        true_lon=float(item["true_lon"]),
                        is_sample=bool(item.get("is_sample", True)),
                    )
                    for item in bench["gcps"]
                ]
                report = evaluate_gcp_accuracy(
                    gcps=gcps,
                    image_width=int(t_raw["image_width"]),
                    image_height=int(t_raw["image_height"]),
                    telemetry=bench_tel,
                    target_error_m=10.0,
                )
                st.session_state["benchmark_accuracy_report"] = report

    with col_upload:
        st.markdown("**Option 2: Upload your own GCP JSON**")
        st.caption(
            "JSON list of `{label, pixel_x, pixel_y, true_lat, true_lon}` evaluated against current sidebar telemetry."
        )
        gcp_file = st.file_uploader(
            "Upload custom GCP JSON",
            type=["json"],
            key="custom_gcp_uploader",
        )
        if gcp_file is not None:
            try:
                raw_gcps = json.loads(gcp_file.getvalue().decode("utf-8"))
                active_summary: DetectionSummary | None = st.session_state.get(
                    "active_detection_summary"
                )
                img_w = active_summary.image_width if active_summary else 960
                img_h = active_summary.image_height if active_summary else 540
                tel = TelemetryConfig(
                    center_lat=float(st.session_state["telemetry_lat"]),
                    center_lon=float(st.session_state["telemetry_lon"]),
                    altitude_m=float(st.session_state["telemetry_alt"]),
                    fov_deg=float(st.session_state["telemetry_fov"]),
                    heading_deg=float(st.session_state["telemetry_heading"]),
                    coord_source="User telemetry + custom GCPs",
                    is_simulated=False,
                )
                gcps = [
                    GCPPoint(
                        label=str(item["label"]),
                        pixel_x=float(item["pixel_x"]),
                        pixel_y=float(item["pixel_y"]),
                        true_lat=float(item["true_lat"]),
                        true_lon=float(item["true_lon"]),
                        is_sample=False,
                    )
                    for item in raw_gcps
                ]
                st.session_state["benchmark_accuracy_report"] = evaluate_gcp_accuracy(
                    gcps=gcps,
                    image_width=img_w,
                    image_height=img_h,
                    telemetry=tel,
                    target_error_m=10.0,
                )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Invalid GCP JSON: {exc}")

    bench_report = st.session_state.get("benchmark_accuracy_report")
    if bench_report is not None:
        if bench_report.status == "VERIFIED_SAMPLE_BENCHMARK":
            st.warning(
                "Sample benchmark result below uses **SIMULATED SAMPLE GCPs** to validate the projection math.",
                icon=":material/science:",
            )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Mean positional error", f"{bench_report.mean_error_m:.2f} m")
        m2.metric("RMSE", f"{bench_report.rmse_m:.2f} m")
        m3.metric("Max error", f"{bench_report.max_error_m:.2f} m")
        target_text = "PASS (<= 10 m)" if bench_report.meets_10m_target else "FAIL (> 10 m)"
        m4.metric("10 m target", target_text)

        st.dataframe(
            pd.DataFrame(bench_report.gcp_errors),
            alt="Ground Control Point positional errors in metres",
            hide_index=True,
        )


def render_response_and_exports_tab() -> None:
    """Render Agent 4 (Rescue Priorities, Explainability, Routing) and Exports."""
    mission: MissionResult | None = st.session_state.get("active_mission_result")
    if mission is None:
        st.info(
            "Run **Image analysis** or **Video analysis** in **Detection Agent** first "
            "to generate rescue priorities, resource dispatch routes, and CSV/GeoJSON exports.",
            icon=":material/emergency:",
        )
    else:
        plan = mission.response_plan
        counts = plan.priority_counts

        st.subheader("Agent 4 — Emergency response plan & dispatch")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Overall priority", plan.overall_priority)
        m2.metric("High priority zones", counts.get("High", 0))
        m3.metric("Medium priority zones", counts.get("Medium", 0))
        m4.metric("Low priority zones", counts.get("Low", 0))

        st.info(plan.executive_summary, icon=":material/campaign:")
        for note in plan.planning_notes:
            st.caption(f"• {note}")

        st.markdown("#### Prioritized rescue recommendations (explainable)")
        badge_colors = {"High": "red", "Medium": "orange", "Low": "green"}
        for action in plan.actions:
            with st.container(border=True):
                h_col1, h_col2 = st.columns([3, 1], vertical_alignment="center")
                with h_col1:
                    st.markdown(
                        f"**{action.zone_id}** — {action.recommended_action}"
                    )
                with h_col2:
                    st.badge(
                        f"{action.priority} priority ({action.priority_score:.0f}/100)",
                        color=badge_colors.get(action.priority, "gray"),
                    )
                st.caption(
                    f"Damage: `{action.damage_level}` ({action.severity_score:.1f}/100) | "
                    f"People: `{action.people_count}` | Vehicles: `{action.vehicle_count}` | "
                    f"Buildings: `{action.building_count}` | Assigned: `{action.assigned_base}`"
                )
                for factor in action.explanation_factors:
                    st.write(f"- {factor}")

        st.markdown("#### Resource allocation & route plan")
        if plan.routes:
            route_rows = [r.to_dict() for r in plan.routes]
            st.dataframe(
                pd.DataFrame(route_rows),
                alt="Emergency resource assignments and estimated offline route distances",
                hide_index=True,
            )
        else:
            st.warning("No dispatch routes available (no bases with available units).")

        st.divider()
        st.markdown("#### Export mission intelligence (CSV & GeoJSON)")
        stem = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_"
            for ch in Path(mission.detection_summary.source_name).stem
        )
        d_col1, d_col2, d_col3 = st.columns(3)
        with d_col1:
            st.download_button(
                "Download geospatial detections CSV",
                data=detections_to_csv_bytes(mission.spatial_report),
                file_name=f"{stem}_detections.csv",
                mime="text/csv",
                icon=":material/table_view:",
                width="stretch",
                key="download_detections_csv_btn",
            )
        with d_col2:
            st.download_button(
                "Download response plan CSV",
                data=response_plan_to_csv_bytes(mission.response_plan),
                file_name=f"{stem}_response_plan.csv",
                mime="text/csv",
                icon=":material/assignment:",
                width="stretch",
                key="download_response_csv_btn",
            )
        with d_col3:
            st.download_button(
                "Download complete GeoJSON",
                data=mission_to_geojson_bytes(mission),
                file_name=f"{stem}_mission.geojson",
                mime="application/geo+json",
                icon=":material/public:",
                width="stretch",
                key="download_geojson_btn",
            )

    st.divider()
    st.markdown("#### Local SQLite mission history (`data/karam.db`)")
    history = load_mission_history(DB_PATH, limit=15)
    if history:
        st.dataframe(
            pd.DataFrame(history),
            alt="Recent KARAM AI mission runs saved in local SQLite database",
            hide_index=True,
        )
    else:
        st.caption("No completed missions logged in SQLite yet.")


def render_sidebar() -> dict[str, object]:
    """Render sidebar controls and return selected detection and telemetry settings."""
    with st.sidebar:
        st.header("Detection controls")
        model_label = st.selectbox(
            "Detection model",
            options=[
                "YOLO-World (People, Vehicles, Buildings, Debris)",
                "YOLOv8n (Fast COCO: People & Vehicles)",
            ],
            index=0,
            key="model_choice_select",
        )
        model_choice = (
            "yolo_world" if model_label.startswith("YOLO-World") else "yolov8n"
        )

        conf_threshold = st.slider(
            "Confidence threshold",
            min_value=0.10,
            max_value=0.80,
            value=0.25,
            step=0.05,
            key="conf_slider",
        )

        if model_choice == "yolo_world":
            raw_classes = st.text_input(
                "Target classes (comma-separated)",
                value=", ".join(DEFAULT_WORLD_CLASSES),
                key="world_classes_input",
            )
            parsed_classes = tuple(
                c.strip() for c in raw_classes.split(",") if c.strip()
            ) or tuple(DEFAULT_WORLD_CLASSES)
        else:
            parsed_classes = tuple(DEFAULT_WORLD_CLASSES)
            st.caption("YOLOv8n filters to COCO person & vehicle classes.")

        st.divider()
        st.subheader("Telemetry & georeferencing")
        telemetry_source_mode = st.selectbox(
            "Coordinate source",
            options=[
                "Sample simulated coordinates",
                "Manual user telemetry",
                "EXIF GPS (auto-detected)",
            ],
            key="telemetry_source_mode",
        )
        center_lat = st.number_input(
            "Scene center latitude",
            format="%.6f",
            key="telemetry_lat",
        )
        center_lon = st.number_input(
            "Scene center longitude",
            format="%.6f",
            key="telemetry_lon",
        )
        altitude_m = st.slider(
            "Drone altitude AGL (m)",
            min_value=15.0,
            max_value=300.0,
            step=5.0,
            key="telemetry_alt",
        )
        fov_deg = st.slider(
            "Camera horizontal FOV (deg)",
            min_value=30.0,
            max_value=120.0,
            step=2.0,
            key="telemetry_fov",
        )
        heading_deg = st.slider(
            "Camera heading (deg from N)",
            min_value=0.0,
            max_value=359.0,
            step=5.0,
            key="telemetry_heading",
        )

        st.divider()
        st.subheader("Windows CPU optimization")
        max_width = st.selectbox(
            "Max frame width (px)",
            options=[640, 960, 1280],
            index=1,
            key="max_width_select",
        )
        imgsz = st.selectbox(
            "YOLO inference size",
            options=[480, 640],
            index=1,
            key="imgsz_select",
        )
        frame_stride = st.slider(
            "Video: process 1 frame every N frames",
            min_value=1,
            max_value=15,
            value=5,
            step=1,
            key="frame_stride_slider",
        )
        max_frames = st.slider(
            "Video: max sampled frames",
            min_value=10,
            max_value=120,
            value=45,
            step=5,
            key="max_frames_slider",
        )

        st.divider()
        st.subheader("Phase status")
        phases = [
            ("Phase 1: Environment & Structure", "Done"),
            ("Phase 2: Detection Agent (YOLO)", "Done"),
            ("Phase 3: Damage & Spatial Agents", "Done"),
            ("Phase 4: Response Agent & Exports", "Done"),
            ("Phase 5: Polish & Demo Scenarios", "Active"),
        ]
        for label, status in phases:
            st.caption(f"**{status}** — {label}")

        env_exp = st.expander("Environment check", expanded=False, on_change="rerun")
        if env_exp.open:
            with env_exp:
                st.caption(f"Python `{platform.python_version()}` ({platform.system()})")
                st.caption(f"SQLite `{sqlite3.sqlite_version}`")
                for import_name, display_name, dist_name in [
                    ("ultralytics", "Ultralytics", "ultralytics"),
                    ("cv2", "OpenCV", "opencv-python"),
                    ("torch", "PyTorch", "torch"),
                    ("clip", "CLIP (for YOLO-World)", "clip"),
                    ("folium", "Folium", "folium"),
                    ("imageio_ffmpeg", "imageio-ffmpeg", "imageio-ffmpeg"),
                ]:
                    status = check_package(import_name, display_name, dist_name)
                    if status["installed"]:
                        st.write(f":green[OK] {status['name']} (`{status['version']}`)")
                    else:
                        st.write(f":orange[Missing] {status['name']}")

    return {
        "model_choice": model_choice,
        "target_classes": parsed_classes,
        "conf_threshold": conf_threshold,
        "max_width": max_width,
        "imgsz": imgsz,
        "frame_stride": frame_stride,
        "max_frames": max_frames,
        "telemetry_source_mode": telemetry_source_mode,
        "center_lat": center_lat,
        "center_lon": center_lon,
        "altitude_m": altitude_m,
        "fov_deg": fov_deg,
        "heading_deg": heading_deg,
    }


def main() -> None:
    """Render the KARAM AI Phase 4 Streamlit dashboard."""
    init_session_state()
    cfg = render_sidebar()

    st.title("KARAM AI")
    st.caption(
        "Agentic AI-Powered Disaster Assessment and Emergency Response System — "
        "4-Agent Pipeline, Interactive Map, Routing & Exports"
    )

    demo_col1, demo_col2 = st.columns([3, 1], vertical_alignment="center")
    with demo_col1:
        active_view = st.segmented_control(
            "Workspace view",
            options=[
                "Detection Agent",
                "Damage & Spatial Map",
                "Emergency Response & Exports",
                "Accuracy Audit (10 m)",
                "4-Agent Pipeline",
                "Limitations & Sample Data",
            ],
            default="Detection Agent",
            key="active_view_selector",
        )
    with demo_col2:
        if st.button(
            "Load sample disaster demo",
            icon=":material/play_circle:",
            width="stretch",
            key="load_sample_demo_btn",
            help="Loads a clearly labeled simulated disaster scenario across all 4 agents in <1 second.",
        ):
            bases = load_sample_resources().get("bases", [])
            orig_rgb, demo_mission = build_sample_demo_mission(
                sample_gcp_path=SAMPLE_GCP_PATH,
                bases=bases,
            )
            save_mission_to_sqlite(demo_mission, DB_PATH)
            st.session_state["image_original_rgb"] = orig_rgb
            st.session_state["image_detection_summary"] = demo_mission.detection_summary
            st.session_state["active_detection_summary"] = demo_mission.detection_summary
            st.session_state["active_damage_report"] = demo_mission.damage_report
            st.session_state["active_spatial_report"] = demo_mission.spatial_report
            st.session_state["active_response_plan"] = demo_mission.response_plan
            st.session_state["active_mission_result"] = demo_mission
            st.session_state["benchmark_accuracy_report"] = (
                demo_mission.spatial_report.accuracy_report
            )

    if active_view == "Damage & Spatial Map":
        render_damage_and_map_tab(cfg)
    elif active_view == "Emergency Response & Exports":
        render_response_and_exports_tab()
    elif active_view == "Accuracy Audit (10 m)":
        render_accuracy_audit_tab()
    elif active_view == "4-Agent Pipeline":
        a1, a2, a3, a4 = st.columns(4)
        with a1:
            st.markdown("#### 1. Detection Agent")
            st.badge("Active (Phase 2)", color="green")
            st.write(
                "Detects people, vehicles, buildings, and debris using YOLO-World / YOLOv8n and OpenCV."
            )
        with a2:
            st.markdown("#### 2. Damage Agent")
            st.badge("Active (Phase 3)", color="green")
            st.write(
                "Evaluates edge fragmentation, flood/smoke/fire cues, and object context to score severity."
            )
        with a3:
            st.markdown("#### 3. Spatial Agent")
            st.badge("Active (Phase 3)", color="green")
            st.write(
                "Projects pixel detections to GPS coordinates, clusters incident zones, and plots the Folium map."
            )
        with a4:
            st.markdown("#### 4. Response Agent")
            st.badge("Active (Phase 4)", color="green")
            st.write(
                "Assigns High/Medium/Low rescue priorities, resources, routes, and CSV/GeoJSON exports."
            )

        mission: MissionResult | None = st.session_state.get("active_mission_result")
        st.divider()
        st.markdown("#### Latest 4-agent execution trace")
        if mission is not None and mission.agent_trace:
            trace_rows = [
                {
                    "step": step.agent_number,
                    "agent": step.agent_name,
                    "status": step.status,
                    "duration_sec": step.duration_sec,
                    "summary": step.summary,
                }
                for step in mission.agent_trace
            ]
            st.dataframe(
                pd.DataFrame(trace_rows),
                alt="Execution trace showing all 4 agents running sequentially",
                hide_index=True,
            )
        else:
            st.info(
                "Run an image or video analysis in **Detection Agent** to view the live 4-agent execution trace."
            )
    elif active_view == "Limitations & Sample Data":
        st.subheader("Known detection & georeferencing limitations")
        st.markdown(
            """
            - **Satellite / nadir detection limits:** General `YOLO-World` (`yolov8s-worldv2.pt`) is trained primarily on ground/angled scenes rather than top-down satellite imagery. Lowering confidence (`0.10–0.15`) and adding `house, roof, rooftop` helps, though dedicated aerial datasets (like xBD) are needed for high-precision rooftop detection.
            - **Rule-based damage scoring:** Agent 2 uses transparent OpenCV visual heuristics (edge fragmentation, flood/smoke/fire color cues) combined with Agent 1 detections; it is not a fine-tuned structural engineering model.
            - **Simulated vs. real coordinates:** Without embedded EXIF GPS or drone telemetry logs, map positions are projected around simulated sample coordinates and explicitly labeled as simulated.
            - **Honest 10 m accuracy policy:** Georeferencing accuracy is reported as **UNVERIFIED** unless real or benchmark Ground Control Points (GCPs) are evaluated.
            """
        )
        st.warning(
            "These emergency bases in `data/resources.json` are simulated sample locations for testing only.",
            title="Simulated sample data",
            icon=":material/warning:",
        )
        bases = load_sample_resources().get("bases", [])
        if bases:
            st.dataframe(
                pd.DataFrame(bases),
                alt="Simulated sample emergency response bases for testing",
                hide_index=True,
            )
    else:
        mode = st.segmented_control(
            "Media input mode",
            options=["Image detection", "Video detection"],
            default="Image detection",
            key="media_mode_selector",
        )
        if mode == "Video detection":
            render_video_detection_panel(cfg)
        else:
            render_image_detection_panel(cfg)


if __name__ == "__main__":
    main()
