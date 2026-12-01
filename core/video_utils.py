"""Image and video loading, annotation, and browser-safe encoding utilities."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageOps

# High-contrast BGR colors per disaster object category
CATEGORY_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "person": (45, 75, 255),      # Vivid red-orange
    "vehicle": (235, 165, 35),    # Cyan-blue
    "building": (0, 195, 255),    # Amber-yellow
    "debris": (210, 75, 220),     # Magenta
    "other": (85, 200, 110),      # Green
}


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS.cc for video frame timestamps."""
    safe_sec = max(0.0, float(seconds))
    minutes = int(safe_sec // 60)
    rem = safe_sec - (minutes * 60)
    return f"{minutes:02d}:{rem:05.2f}"


def load_image_bgr(image_bytes: bytes, max_width: int = 1280) -> np.ndarray:
    """Decode uploaded image bytes into an OpenCV BGR array with optional downscaling."""
    from io import BytesIO

    pil_img = Image.open(BytesIO(image_bytes))
    pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    rgb = np.array(pil_img)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return resize_frame_to_max_width(bgr, max_width=max_width)


def resize_frame_to_max_width(frame_bgr: np.ndarray, max_width: int = 960) -> np.ndarray:
    """Resize a frame proportionally if wider than max_width, keeping even dimensions."""
    height, width = frame_bgr.shape[:2]
    if max_width > 0 and width > max_width:
        scale = max_width / float(width)
        new_w = int(round(width * scale))
        new_h = int(round(height * scale))
    else:
        new_w, new_h = width, height

    # Ensure even width/height for yuv420p H.264 video encoding
    new_w = max(2, new_w - (new_w % 2))
    new_h = max(2, new_h - (new_h % 2))
    if (new_w, new_h) != (width, height):
        return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return frame_bgr


def draw_detections_on_frame(
    frame_bgr: np.ndarray,
    detections: list[tuple[tuple[int, int, int, int], str, str, float]],
) -> np.ndarray:
    """Draw bounding boxes, class labels, and confidence scores onto a BGR frame.

    Args:
        frame_bgr: Input image array in BGR order.
        detections: List of (bbox_xyxy, class_name, category, confidence).
    """
    annotated = frame_bgr.copy()
    frame_h, frame_w = annotated.shape[:2]
    thickness = max(2, min(4, frame_w // 400))
    font_scale = max(0.45, min(0.75, frame_w / 1400.0))

    for (x1, y1, x2, y2), class_name, category, conf in detections:
        color = CATEGORY_COLORS_BGR.get(category, CATEGORY_COLORS_BGR["other"])
        px1 = max(0, min(frame_w - 1, int(x1)))
        py1 = max(0, min(frame_h - 1, int(y1)))
        px2 = max(0, min(frame_w - 1, int(x2)))
        py2 = max(0, min(frame_h - 1, int(y2)))

        cv2.rectangle(annotated, (px1, py1), (px2, py2), color, thickness)

        label = f"{class_name} {conf:.2f}"
        (txt_w, txt_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
        )
        pad = 4
        box_top = max(0, py1 - txt_h - baseline - pad * 2)
        box_bottom = box_top + txt_h + baseline + pad * 2
        box_right = min(frame_w, px1 + txt_w + pad * 2)

        cv2.rectangle(annotated, (px1, box_top), (box_right, box_bottom), color, -1)
        text_color = (255, 255, 255) if sum(color) < 480 else (15, 15, 15)
        cv2.putText(
            annotated,
            label,
            (px1 + pad, box_bottom - baseline - pad),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            1,
            cv2.LINE_AA,
        )

    return annotated


def get_video_metadata(video_path: str | Path) -> dict[str, float | int]:
    """Read FPS, frame count, dimensions, and duration from a video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0:
            fps = 24.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = total_frames / fps if total_frames > 0 else 0.0
        return {
            "fps": fps,
            "total_frames": total_frames,
            "width": width,
            "height": height,
            "duration_sec": duration,
        }
    finally:
        cap.release()


@contextmanager
def open_browser_video_writer(
    output_path: str | Path,
    width: int,
    height: int,
    fps: float,
) -> Iterator[tuple[str, object]]:
    """Open an H.264 MP4 writer via imageio-ffmpeg with OpenCV fallback.

    Yields a tuple of (backend_name, write_bgr_frame_callable).
    """
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    safe_fps = max(1.0, float(fps))
    even_w = max(2, int(width) - (int(width) % 2))
    even_h = max(2, int(height) - (int(height) % 2))

    try:
        writer_gen = imageio_ffmpeg.write_frames(
            str(out_file),
            size=(even_w, even_h),
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            fps=safe_fps,
            codec="libx264",
            macro_block_size=2,
            ffmpeg_log_level="error",
        )
        writer_gen.send(None)

        def write_rgb_from_bgr(frame_bgr: np.ndarray) -> None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            writer_gen.send(np.ascontiguousarray(rgb))

        try:
            yield "ffmpeg-libx264", write_rgb_from_bgr
        finally:
            writer_gen.close()
        return
    except Exception:
        # Fallback to OpenCV mp4v if H.264 pipe fails on a specific system
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        cv_writer = cv2.VideoWriter(str(out_file), fourcc, safe_fps, (even_w, even_h))
        if not cv_writer.isOpened():
            raise RuntimeError(f"Failed to open video writer for {out_file}")

        def write_bgr(frame_bgr: np.ndarray) -> None:
            cv_writer.write(frame_bgr)

        try:
            yield "opencv-mp4v", write_bgr
        finally:
            cv_writer.release()
