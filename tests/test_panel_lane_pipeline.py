"""Lane analysis in the existing worker pipeline, raw/BEV isolation and failure recovery."""
import time
import unittest

import numpy as np
import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import CameraInfo
from PyQt5.QtWidgets import QApplication

from robot_panel.camera_pipeline import CameraPipeline
from robot_panel.image_processing import ImageSettings
from robot_panel.lane_detection import LaneDetector, empty_result
from robot_panel.perspective_correction import CalibrationError
from robot_panel.window import PanelWindow
from test_panel_lane_detection import road

app = QApplication.instance() or QApplication(["lane-unit-tests", "-platform", "offscreen"])


class IdentityCalibration:
    identifier = "unit-ground/line"
    approximate = False
    reference_x = 159.5

    def check_info(self, info):
        if info is None:
            raise CalibrationError("No camera info")

    def warp(self, rgb):
        return rgb.copy(), np.ones(rgb.shape[:2], bool)


class Calibrations:
    def get(self, key):
        return IdentityCalibration()


def sample(image=None, version=1, arrival=1):
    message = CvBridge().cv2_to_imgmsg(road() if image is None else image, "rgb8")
    message.header.stamp = rospy.Time.from_sec(1)
    return version, message, arrival


def information():
    return CameraInfo(width=320, height=240)


class LanePipelineTests(unittest.TestCase):
    def test_measurement_is_ready_before_render_and_reused_by_display(self):
        worker = CameraPipeline(CvBridge(), Calibrations())
        display = CameraPipeline(CvBridge(), Calibrations())
        raw = sample()
        settings = ImageSettings(lane_enabled=True, line_perspective=True, lane_debug="yellow")
        worker.process("line", raw, settings, 1, camera_info=information(), measurement_only=True)
        self.assertEqual(worker.lanes["line"]["state"], "detected")
        self.assertNotIn("line", worker.images)
        self.assertNotIn("line", worker.lane_debug_images)

        display.reuse_measurement("line", raw[0], worker.measurement_cache("line"))
        display.process("line", raw, settings, 1, camera_info=information())
        self.assertIn("line", display.images)
        self.assertIn("line", display.lane_debug_images)
        self.assertEqual(display.lanes["line"]["center"], worker.lanes["line"]["center"])
        self.assertEqual(display.detection_counts["line"], 0)
        self.assertEqual(display.warp_counts["line"], 0)

    def test_disabled_detector_does_no_work(self):
        pipeline = CameraPipeline(CvBridge(), Calibrations())
        pipeline.process("line", sample(), ImageSettings(), 1)
        self.assertFalse(pipeline.detection_counts)
        self.assertFalse(pipeline.lanes)
        self.assertFalse(pipeline.lane_cache)

    def test_original_analysis_needs_no_calibration_or_warp(self):
        pipeline = CameraPipeline(CvBridge())
        pipeline.process("line", sample(), ImageSettings(lane_enabled=True, lane_source="original"), 1)
        self.assertEqual(pipeline.lanes["line"]["state"], "detected")
        self.assertEqual(pipeline.lanes["line"]["coordinate_system"], "line/original/pixels")
        self.assertFalse(pipeline.warp_counts)

    def test_bev_analysis_and_modes_reuse_one_unannotated_geometry(self):
        pipeline = CameraPipeline(CvBridge(), Calibrations())
        raw = sample()
        unchanged = bytes(raw[1].data)
        results = []
        for mode in range(5):
            settings = ImageSettings(lane_enabled=True, lane_source="bev", line_perspective=True,
                                     line_mode=mode, show_text=bool(mode % 2), lane_debug="yellow")
            pipeline.process("line", raw, settings, 1, camera_info=information())
            results.append(pipeline.lanes["line"]["center"])
        self.assertEqual(pipeline.detection_counts["line"], 1)
        self.assertEqual(pipeline.warp_counts["line"], 1)
        self.assertTrue(all(center == results[0] for center in results))
        self.assertEqual(bytes(raw[1].data), unchanged)

    def test_coordinate_mismatch_never_draws_overlay_on_other_geometry(self):
        pipeline = CameraPipeline(CvBridge(), Calibrations())
        pipeline.process("line", sample(), ImageSettings(lane_enabled=True, lane_source="bev"), 1, camera_info=information())
        result = pipeline.lanes["line"]
        self.assertEqual(result["state"], "detected")
        self.assertFalse(result["overlay_on_main"])
        self.assertFalse(result["display_geometry_matches"])

    def test_bad_bev_calibration_blocks_analysis_and_clears_old_coordinates(self):
        pipeline = CameraPipeline(CvBridge(), Calibrations())
        settings = ImageSettings(lane_enabled=True, line_perspective=True)
        pipeline.process("line", sample(), settings, 1, camera_info=information())
        pipeline.process("line", sample(version=2), settings, 1, camera_info=information(), tf_error="No TF")
        self.assertEqual(pipeline.lanes["line"]["state"], "blocked")
        self.assertIsNone(pipeline.lanes["line"]["center"])
        self.assertIn("line", pipeline.images)
        self.assertFalse(pipeline.images["line"]["perspective"]["applied"])
        pipeline.process("line", sample(version=3), settings, 1, camera_info=information())
        self.assertEqual(pipeline.lanes["line"]["state"], "detected")

    def test_bad_config_keeps_camera_and_other_functions_alive(self):
        pipeline = CameraPipeline(CvBridge(), lane_detector=LaneDetector(path="/missing-lanes.json"))
        pipeline.process("line", sample(), ImageSettings(lane_enabled=True, lane_source="original"), 1)
        self.assertEqual(pipeline.lanes["line"]["state"], "blocked")
        self.assertEqual(pipeline.states["line"]["state"], "live")

    def test_missing_error_stale_and_recovery_do_not_retain_values(self):
        pipeline = CameraPipeline(CvBridge())
        settings = ImageSettings(lane_enabled=True, lane_source="original")
        pipeline.process("line", sample(), settings, 1)
        bad = sample(version=2)
        bad[1].data = b"corrupt"
        pipeline.process("line", bad, settings, 1)
        self.assertEqual(pipeline.lanes["line"]["state"], "error")
        self.assertIsNone(pipeline.lanes["line"]["center"])
        pipeline.process("line", sample(version=3), settings, 1)
        self.assertEqual(pipeline.lanes["line"]["state"], "detected")
        pipeline.process("line", sample(version=3), settings, 2.6)
        self.assertEqual(pipeline.lanes["line"]["state"], "stale")
        self.assertFalse(pipeline.lane_cache)
        pipeline.process("line", None, settings, 2.6)
        self.assertEqual(pipeline.lanes["line"]["state"], "waiting")

    def test_overlay_and_text_are_independent_and_disable_clears_caches(self):
        pipeline = CameraPipeline(CvBridge())
        raw = sample()
        pipeline.process("line", raw, ImageSettings(lane_enabled=True, lane_source="original", show_text=False), 1)
        overlay_image = pipeline.images["line"]["image"]
        pipeline.process("line", raw, ImageSettings(lane_enabled=True, lane_source="original", lane_overlay=False), 1)
        clean_image = pipeline.images["line"]["image"]
        self.assertNotEqual(overlay_image, clean_image)
        self.assertEqual(pipeline.lanes["line"]["state"], "detected")
        self.assertEqual(pipeline.detection_counts["line"], 1)
        pipeline.process("line", raw, ImageSettings(), 1)
        self.assertEqual(pipeline.images["line"]["image"], clean_image)
        self.assertFalse(pipeline.lanes)
        self.assertFalse(pipeline.lane_cache)

    def test_active_camera_switch_does_not_keep_other_camera_results(self):
        pipeline = CameraPipeline(CvBridge())
        for camera in ("line", "front", "line"):
            settings = ImageSettings(lane_enabled=True, lane_camera=camera, lane_source="original", lane_debug="result")
            for key in ("front", "line"):
                pipeline.process(key, sample(), settings, 1)
            self.assertEqual(set(pipeline.lanes), {camera})
            self.assertEqual(set(pipeline.lane_cache), {camera})
            self.assertEqual(set(pipeline.lane_debug_images), {camera})

    def test_card_stale_values_cleared_and_gui_selectors_keep_source_consistent(self):
        window = PanelWindow(start_ros=False)
        window.lane_card.enable.setChecked(True)
        self.assertTrue(window.image_controls.perspective_checks["line"].isChecked())
        window.image_controls.perspective_checks["line"].setChecked(False)
        self.assertEqual(window.bridge.image_options().lane_source, "original")
        window.lane_card.source.setCurrentIndex(window.lane_card.source.findData("bev"))
        self.assertTrue(window.bridge.image_options().line_perspective)
        pipeline = CameraPipeline(CvBridge())
        pipeline.process("line", sample(arrival=time.monotonic()-2), ImageSettings(lane_enabled=True, lane_source="original"), time.monotonic()-2)
        window.lane_card.source.setCurrentIndex(window.lane_card.source.findData("original"))
        window.lane_card.update_result(pipeline.lanes["line"])
        self.assertEqual(window.lane_card.last_result["state"], "stale")
        self.assertEqual(window.lane_card.values["center"].text(), "—")
        window.close()


if __name__ == "__main__":
    unittest.main()
