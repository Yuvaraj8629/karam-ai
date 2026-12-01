"""Agent 1: Detection Agent for disaster images and drone videos."""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from agents.base import DetectionRecord, DetectionSummary
from core.video_utils import (
    draw_detections_on_frame,
    format_timestamp,
    get_video_metadata,
    open_browser_video_writer,
    resize_frame_to_max_width,
)

DEFAULT_WORLD_CLASSES: list[str] = [
    "person",
    "car",
    "truck",
    "bus",
    "motorcycle",
    "boat",
    "building",
    "damaged building",
    "debris",
]

COCO_DISASTER_WHITELIST: set[str] = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
}

VEHICLE_CLASSES: set[str] = {
    "car",
    "truck",
    "bus",
    "motorcycle",
    "bicycle",
    "boat",
    "train",
    "airplane",
    "vehicle",
}

BUILDING_CLASSES: set[str] = {
    "building",
    "damaged building",
    "house",
    "structure",
    "collapsed building",
}

DEBRIS_CLASSES: set[str] = {
    "debris",
    "rubble",
    "wreckage",
}


def categorize_class(class_name: str) -> str:
    """Map raw YOLO class labels into KARAM AI disaster categories."""
    normalized = class_name.strip().lower()
    if normalized == "person":
        return "person"
    if normalized in VEHICLE_CLASSES:
        return "vehicle"
    if normalized in BUILDING_CLASSES:
        return "building"
    if normalized in DEBRIS_CLASSES:
        return "debris"
    return "other"


def load_yolo_model(
    model_choice: str = "yolo_world",
    target_classes: list[str] | None = None,
    weights_dir: str | Path | None = None,
) -> tuple[Any, str, str]:
    """Load YOLO-World or standard YOLOv8n model.

    Returns:
        Tuple of (loaded_model, resolved_model_label, device_label).
    """
    import torch
    from ultralytics import YOLO, YOLOWorld

    device_label = "cuda" if torch.cuda.is_available() else "cpu"
    classes = [c.strip() for c in (target_classes or DEFAULT_WORLD_CLASSES) if c.strip()]

    if model_choice == "yolo_world":
        weights_name = "yolov8s-worldv2.pt"
        if weights_dir is not None:
            candidate = Path(weights_dir) / weights_name
            if candidate.exists():
                weights_name = str(candidate)
        model = YOLOWorld(weights_name)
        model.set_classes(classes)
        return model, "YOLO-World (yolov8s-worldv2)", device_label

    weights_name = "yolov8n.pt"
    if weights_dir is not None:
        candidate = Path(weights_dir) / weights_name
        if candidate.exists():
            weights_name = str(candidate)
    model = YOLO(weights_name)
    return model, "YOLOv8n (COCO fast)", device_label


class DetectionAgent:
    """Agent 1: Detects people, vehicles, buildings, and debris in media."""

    def __init__(
        self,
        model: Any,
        model_label: str = "YOLO",
        device_label: str = "cpu",
        filter_coco_to_disaster: bool = True,
    ) -> None:
        self.model = model
        self.model_label = model_label
        self.device_label = device_label
        self.filter_coco_to_disaster = filter_coco_to_disaster

    def _extract_frame_detections(
        self,
        frame_bgr: np.ndarray,
        conf_threshold: float,
        imgsz: int,
    ) -> list[tuple[tuple[int, int, int, int], str, str, float]]:
        """Run YOLO inference on a single BGR frame and return parsed boxes."""
        results = self.model.predict(
            source=frame_bgr,
            conf=conf_threshold,
            imgsz=imgsz,
            verbose=False,
        )
        if not results:
            return []

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        names_map = getattr(result, "names", None) or getattr(self.model, "names", {})
        parsed: list[tuple[tuple[int, int, int, int], str, str, float]] = []

        is_coco_model = "YOLOv8n" in self.model_label
        xyxy_list = boxes.xyxy.tolist()
        conf_list = boxes.conf.tolist()
        cls_list = boxes.cls.tolist()

        for coords, conf, cls_idx in zip(xyxy_list, conf_list, cls_list):
            idx = int(cls_idx)
            if isinstance(names_map, dict):
                raw_name = str(names_map.get(idx, f"class_{idx}"))
            elif isinstance(names_map, (list, tuple)) and 0 <= idx < len(names_map):
                raw_name = str(names_map[idx])
            else:
                raw_name = f"class_{idx}"

            if is_coco_model and self.filter_coco_to_disaster:
                if raw_name.lower() not in COCO_DISASTER_WHITELIST:
                    continue

            x1, y1, x2, y2 = (int(round(v)) for v in coords)
            category = categorize_class(raw_name)
            parsed.append(((x1, y1, x2, y2), raw_name, category, float(conf)))

        return parsed

    def analyze_image(
        self,
        image_bgr: np.ndarray,
        source_name: str = "uploaded_image",
        conf_threshold: float = 0.25,
        imgsz: int = 640,
    ) -> DetectionSummary:
        """Detect disaster-relevant objects in a single image."""
        start_time = time.perf_counter()
        height, width = image_bgr.shape[:2]

        raw_detections = self._extract_frame_detections(
            image_bgr, conf_threshold=conf_threshold, imgsz=imgsz
        )
        annotated_bgr = draw_detections_on_frame(image_bgr, raw_detections)
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        records: list[DetectionRecord] = []
        counts: Counter[str] = Counter()
        for det_id, (bbox, cls_name, category, conf) in enumerate(raw_detections, start=1):
            x1, y1, x2, y2 = bbox
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            counts[category] += 1
            records.append(
                DetectionRecord(
                    detection_id=det_id,
                    frame_index=0,
                    timestamp_sec=0.0,
                    timestamp_label="00:00.00",
                    class_name=cls_name,
                    category=category,
                    confidence=conf,
                    bbox_xyxy=bbox,
                    center_xy=(cx, cy),
                )
            )

        elapsed = time.perf_counter() - start_time
        return DetectionSummary(
            media_type="image",
            source_name=source_name,
            model_used=self.model_label,
            device_used=self.device_label,
            image_width=width,
            image_height=height,
            frames_processed=1,
            total_video_frames=1,
            processing_seconds=round(elapsed, 2),
            category_counts=dict(counts),
            detections=records,
            annotated_image_rgb=annotated_rgb,
        )

    def analyze_video(
        self,
        video_path: str | Path,
        output_path: str | Path,
        source_name: str = "uploaded_video.mp4",
        conf_threshold: float = 0.25,
        frame_stride: int = 5,
        max_frames_to_process: int = 60,
        max_width: int = 960,
        imgsz: int = 640,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> DetectionSummary:
        """Detect objects on sampled video frames and export an annotated MP4."""
        start_time = time.perf_counter()
        meta = get_video_metadata(video_path)
        orig_fps = float(meta["fps"])
        total_frames = int(meta["total_frames"])
        stride = max(1, int(frame_stride))

        estimated_samples = (
            max(1, (total_frames + stride - 1) // stride) if total_frames > 0 else max_frames_to_process
        )
        planned_samples = min(max_frames_to_process, estimated_samples)
        output_fps = max(1.0, orig_fps / stride)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Unable to open video: {video_path}")

        records: list[DetectionRecord] = []
        counts: Counter[str] = Counter()
        notes: list[str] = []
        processed = 0
        det_counter = 0
        frame_idx = 0
        out_w = 0
        out_h = 0
        writer_backend = "unknown"

        writer_ctx = None
        write_fn = None

        try:
            while processed < max_frames_to_process:
                ok, frame_bgr = cap.read()
                if not ok:
                    break

                if frame_idx % stride == 0:
                    resized_bgr = resize_frame_to_max_width(frame_bgr, max_width=max_width)
                    if writer_ctx is None:
                        out_h, out_w = resized_bgr.shape[:2]
                        writer_ctx = open_browser_video_writer(
                            output_path=output_path,
                            width=out_w,
                            height=out_h,
                            fps=output_fps,
                        )
                        writer_backend, write_fn = writer_ctx.__enter__()

                    raw_detections = self._extract_frame_detections(
                        resized_bgr, conf_threshold=conf_threshold, imgsz=imgsz
                    )
                    annotated_bgr = draw_detections_on_frame(resized_bgr, raw_detections)

                    timestamp_sec = frame_idx / orig_fps
                    ts_label = format_timestamp(timestamp_sec)
                    cv2.putText(
                        annotated_bgr,
                        f"Frame {frame_idx} | {ts_label}",
                        (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    write_fn(annotated_bgr)

                    for bbox, cls_name, category, conf in raw_detections:
                        det_counter += 1
                        x1, y1, x2, y2 = bbox
                        counts[category] += 1
                        records.append(
                            DetectionRecord(
                                detection_id=det_counter,
                                frame_index=frame_idx,
                                timestamp_sec=timestamp_sec,
                                timestamp_label=ts_label,
                                class_name=cls_name,
                                category=category,
                                confidence=conf,
                                bbox_xyxy=bbox,
                                center_xy=((x1 + x2) // 2, (y1 + y2) // 2),
                            )
                        )

                    processed += 1
                    if progress_callback is not None:
                        progress_callback(processed, max(1, planned_samples))

                frame_idx += 1

            if total_frames > 0 and frame_idx < total_frames and processed >= max_frames_to_process:
                notes.append(
                    f"Stopped after {max_frames_to_process} sampled frames to keep Windows CPU processing responsive."
                )
            notes.append(f"Annotated video encoded with {writer_backend} at {output_fps:.1f} FPS.")
        finally:
            if writer_ctx is not None:
                writer_ctx.__exit__(None, None, None)
            cap.release()

        if processed == 0:
            raise ValueError("No readable video frames were found in the uploaded file.")

        elapsed = time.perf_counter() - start_time
        return DetectionSummary(
            media_type="video",
            source_name=source_name,
            model_used=self.model_label,
            device_used=self.device_label,
            image_width=out_w,
            image_height=out_h,
            frames_processed=processed,
            total_video_frames=total_frames,
            processing_seconds=round(elapsed, 2),
            category_counts=dict(counts),
            detections=records,
            annotated_video_path=str(output_path),
            notes=notes,
        )
