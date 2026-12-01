"""Phase 5 end-to-end tests for one-click sample demo and all 6 UI views."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from core.demo_utils import build_sample_demo_mission

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Phase5DemoTests(unittest.TestCase):
    """Verify bundled sample demo mission and all Streamlit workspace views."""

    def test_sample_demo_mission_pipeline(self) -> None:
        bases = json.loads(
            (PROJECT_ROOT / "data" / "resources.json").read_text(encoding="utf-8")
        )["bases"]
        gcp_path = PROJECT_ROOT / "data" / "samples" / "sample_gcp_benchmark.json"

        orig_rgb, mission = build_sample_demo_mission(gcp_path, bases)
        self.assertEqual(orig_rgb.shape, (540, 960, 3))
        self.assertEqual(len(mission.agent_trace), 4)
        self.assertEqual(mission.response_plan.overall_priority, "High")
        self.assertGreaterEqual(len(mission.response_plan.routes), 1)
        acc = mission.spatial_report.accuracy_report
        self.assertIsNotNone(acc)
        assert acc is not None
        self.assertEqual(acc.status, "VERIFIED_SAMPLE_BENCHMARK")
        self.assertTrue(acc.meets_10m_target)

    def test_app_sample_demo_and_all_views(self) -> None:
        app_path = str(PROJECT_ROOT / "app.py")
        at = AppTest.from_file(app_path).run(timeout=30)
        self.assertFalse(at.exception)

        # Trigger one-click Sample Disaster Demo
        at.button(key="load_sample_demo_btn").click().run(timeout=30)
        self.assertFalse(at.exception)
        self.assertIsNotNone(at.session_state["active_mission_result"])

        # Visit every workspace view to verify zero runtime exceptions
        for view in [
            "Damage & Spatial Map",
            "Emergency Response & Exports",
            "Accuracy Audit (10 m)",
            "4-Agent Pipeline",
            "Limitations & Sample Data",
            "Detection Agent",
        ]:
            at.segmented_control(key="active_view_selector").set_value(view).run(
                timeout=30
            )
            self.assertFalse(at.exception, f"Exception in view: {view}")


if __name__ == "__main__":
    unittest.main()
