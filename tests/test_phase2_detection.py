"""Phase 2 tests for video utilities, DetectionAgent, and Streamlit UI."""

from __future__ import annotations

import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

from agents.detection_agent import DetectionAgent, categorize_class
from core.video_utils import (
    draw_detections_on_frame,
    format_timestamp,
    get_video_metadata,
    load_image_bgr,
    open_browser_video_writer,
    resize_frame_to_max_width,
)


class _FakeBoxes:
    """Minimal stand-in matching ultralytics Results.boxes attributes."""

    def __init__(self, xyxy: list[list[float]], conf: list[float], cls: list[float]) -> None:
        self.xyxy = np.array(xyxy, dtype=float)
        self.conf = np.array(conf, dtype=float)
        self.cls = np.array(cls, dtype=float)

    def __len__(self) -> int:
        return len(self.cls)


class _FakeResult:
    """Minimal stand-in matching ultralytics Results."""

    def __init__(self, boxes: _FakeBoxes, names: dict[int, str]) -> None:
        self.boxes = boxes
        self.names = names


class _FakeModel:
    """Deterministic fake YOLO/YOLO-World model for offline unit testing."""

    def __init__(self, names: dict[int, str], boxes: _FakeBoxes) -> None:
        self.names = names
        self._boxes = boxes

    def predict(self, source, conf: float = 0.25, imgsz: int = 640, verbose: bool = False):  # noqa: ANN001
        return [_FakeResult(self._boxes, self.names)]


class Phase2DetectionTests(unittest.TestCase):
    """Verify Phase 2 utilities, DetectionAgent, and Streamlit app."""

    def test_categorize_class(self) -> None:
        self.assertEqual(categorize_class("person"), "person")
        self.assertEqual(categorize_class("car"), "vehicle")
        self.assertEqual(categorize_class("Truck"), "vehicle")
        self.assertEqual(categorize_class("damaged building"), "building")
        self.assertEqual(categorize_class("debris"), "debris")
        self.assertEqual(categorize_class("tree"), "other")

    def test_format_timestamp_and_resize(self) -> None:
        self.assertEqual(format_timestamp(0), "00:00.00")
        self.assertEqual(format_timestamp(65.5), "01:05.50")

        odd_img = np.zeros((301, 1001, 3), dtype=np.uint8)
        resized = resize_frame_to_max_width(odd_img, max_width=640)
        self.assertEqual(resized.shape[1], 640)
        self.assertEqual(resized.shape[0] % 2, 0)

    def test_load_and_draw_image(self) -> None:
        rgb = np.full((240, 320, 3), 120, dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="PNG")

        bgr = load_image_bgr(buf.getvalue(), max_width=640)
        self.assertEqual(bgr.shape, (240, 320, 3))

        annotated = draw_detections_on_frame(
            bgr,
            [((20, 30, 120, 180), "person", "person", 0.91)],
        )
        self.assertEqual(annotated.shape, bgr.shape)
        self.assertFalse(np.array_equal(bgr, annotated))

    def test_detection_agent_image_and_coco_filter(self) -> None:
        names = {0: "person", 2: "car", 16: "dog"}
        boxes = _FakeBoxes(
            xyxy=[[10, 10, 60, 120], [80, 50, 200, 140], [210, 80, 260, 130]],
            conf=[0.92, 0.85, 0.77],
            cls=[0, 2, 16],
        )
        fake_model = _FakeModel(names=names, boxes=boxes)
        agent = DetectionAgent(
            model=fake_model,
            model_label="YOLOv8n (COCO fast)",
            device_label="cpu",
            filter_coco_to_disaster=True,
        )

        img_bgr = np.zeros((240, 320, 3), dtype=np.uint8)
        summary = agent.analyze_image(img_bgr, source_name="test_scene.jpg")

        self.assertEqual(summary.media_type, "image")
        self.assertEqual(len(summary.detections), 2)  # dog filtered out in COCO mode
        self.assertEqual(summary.category_counts, {"person": 1, "vehicle": 1})
        self.assertIsNotNone(summary.annotated_image_rgb)

    def test_detection_agent_video_pipeline(self) -> None:
        names = {0: "person", 1: "building", 2: "car"}
        boxes = _FakeBoxes(
            xyxy=[[15, 20, 55, 110], [100, 30, 240, 190]],
            conf=[0.88, 0.74],
            cls=[0, 1],
        )
        fake_model = _FakeModel(names=names, boxes=boxes)
        agent = DetectionAgent(
            model=fake_model,
            model_label="YOLO-World (yolov8s-worldv2)",
            device_label="cpu",
        )

        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            in_video = tmp_dir / "sample_in.mp4"
            out_video = tmp_dir / "sample_out.mp4"

            with open_browser_video_writer(in_video, width=320, height=240, fps=10.0) as (_, write_fn):
                for i in range(10):
                    frame = np.full((240, 320, 3), 40 + i * 10, dtype=np.uint8)
                    write_fn(frame)

            progress_calls: list[tuple[int, int]] = []
            summary = agent.analyze_video(
                video_path=in_video,
                output_path=out_video,
                source_name="sample_in.mp4",
                frame_stride=2,
                max_frames_to_process=10,
                max_width=320,
                progress_callback=lambda done, total: progress_calls.append((done, total)),
            )

            self.assertEqual(summary.media_type, "video")
            self.assertEqual(summary.frames_processed, 5)
            self.assertEqual(len(summary.detections), 10)  # 2 detections x 5 sampled frames
            self.assertEqual(summary.category_counts, {"person": 5, "building": 5})
            self.assertTrue(out_video.exists())
            self.assertGreater(out_video.stat().st_size, 0)
            self.assertEqual(len(progress_calls), 5)

            out_meta = get_video_metadata(out_video)
            self.assertEqual(out_meta["total_frames"], 5)

    def test_streamlit_app_renders_cleanly(self) -> None:
        app_path = str(Path(__file__).resolve().parent.parent / "app.py")
        at = AppTest.from_file(app_path).run(timeout=30)
        self.assertFalse(at.exception)

        # Switch segmented control to Video detection and verify clean rerun
        at.segmented_control(key="media_mode_selector").set_value("Video detection").run(timeout=30)
        self.assertFalse(at.exception)

        # Switch model selector to YOLOv8n and verify clean rerun
        at.selectbox(key="model_choice_select").select("YOLOv8n (Fast COCO: People & Vehicles)").run(timeout=30)
        self.assertFalse(at.exception)


if __name__ == "__main__":
    unittest.main()
