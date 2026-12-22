"""Ground homography, config validation and the existing latest-frame pipeline."""
import copy
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import rospy
from cv_bridge import CvBridge
from PyQt5.QtWidgets import QApplication
from sensor_msgs.msg import CameraInfo

from robot_panel.perspective_correction import (CameraCalibration, CalibrationError,
    PerspectiveCalibrations, mark_unavailable)
from robot_panel.image_processing import ImageSettings, process_rgb, display_rgb
from robot_panel.camera_pipeline import CameraPipeline

app = QApplication.instance() or QApplication(["perspective-unit-tests", "-platform", "offscreen"])


def entry(key="front"):
    source = [[0, 0], [31, 0], [31, 23], [0, 23]]
    target = copy.deepcopy(source)
    if key == "line":
        source = [[4, 0], [27, 0], [31, 23], [0, 23]]
    return {"topic": "/camera/image" if key == "front" else "/camera_line/image",
            "source_size": [32, 24], "output_size": [32, 24],
            "source_points": source, "target_points": target,
            "homography": cv2.getPerspectiveTransform(np.float32(source), np.float32(target)).tolist(),
            "pixels_per_metre": 100, "ground_bounds_m": {"left": .16, "right": -.15, "near": 0, "far": .23},
            "method": "unit_fixture", "approximate": False, "limitations": [], "tf": {},
            "camera_info": {"frame_id": key, "K": [1., 0, 16, 0, 1., 12, 0, 0, 1.],
                            "D": [0.]*5, "P": [0.]*12, "R": [0.]*9, "distortion_model": "plumb_bob"}}


def info(key="front"):
    data = entry(key)["camera_info"]
    message = CameraInfo(width=32, height=24)
    message.header.frame_id = key
    for name in ("K", "D", "P", "R", "distortion_model"):
        setattr(message, name, data[name])
    return message


def store():
    result = PerspectiveCalibrations("/no/such/file")
    result.cameras = {key: CameraCalibration(key, entry(key), "unit") for key in ("front", "line")}
    return result


def sample():
    rgb = np.arange(24*32*3, dtype=np.uint8).reshape(24, 32, 3)
    message = CvBridge().cv2_to_imgmsg(rgb, "rgb8")
    message.header.stamp = rospy.Time.from_sec(1)
    return rgb, (1, message, 1.)


class PerspectiveTests(unittest.TestCase):
    def test_known_points_and_isotropic_metric_grid(self):
        calibration = CameraCalibration("line", entry("line"), "unit")
        projected = cv2.perspectiveTransform(calibration.source[None], calibration.matrix)[0]
        np.testing.assert_allclose(projected, calibration.target, atol=1e-8)
        self.assertEqual(calibration.ppm, 100)

    def test_real_camera_config_has_independent_matrices(self):
        calibrations = PerspectiveCalibrations()
        self.assertEqual(calibrations.errors, {})
        self.assertFalse(np.allclose(calibrations.get("front").matrix, calibrations.get("line").matrix))
        self.assertTrue(calibrations.get("front").approximate)
        self.assertFalse(calibrations.get("line").approximate)

    def test_singular_nonfinite_matrices_rejected(self):
        for matrix in (np.zeros((3, 3)), np.diag([1, 1, 0]), np.full((3, 3), np.nan), np.ones((2, 3))):
            data = entry()
            data["homography"] = matrix.tolist()
            with self.assertRaises(CalibrationError):
                CameraCalibration("front", data, "unit")

    def test_degenerate_crossed_points_rejected(self):
        for points in ([[0, 0]]*4, [[0, 0], [31, 23], [31, 0], [0, 23]]):
            data = entry()
            data["source_points"] = points
            with self.assertRaises(CalibrationError):
                CameraCalibration("front", data, "unit")

    def test_inconsistent_matrix_rejected(self):
        data = entry()
        data["homography"][0][2] = 1
        with self.assertRaises(CalibrationError):
            CameraCalibration("front", data, "unit")

    def test_horizon_inside_patch_rejected(self):
        data = entry()
        data["homography"][2] = [1, 0, -10]
        with self.assertRaises(CalibrationError):
            CameraCalibration("front", data, "unit")

    def test_nonisotropic_scale_rejected(self):
        data = entry()
        data["ground_bounds_m"]["far"] = .46
        with self.assertRaises(CalibrationError):
            CameraCalibration("front", data, "unit")

    def test_resolution_and_dtype_checked(self):
        calibration = CameraCalibration("front", entry(), "unit")
        for rgb in (np.zeros((48, 64, 3), np.uint8), np.zeros((24, 32, 3), float)):
            with self.assertRaises(ValueError):
                calibration.warp(rgb)

    def test_source_is_preserved_and_no_memory_is_shared(self):
        calibration = CameraCalibration("front", entry(), "unit")
        rgb, _ = sample()
        before = rgb.copy()
        corrected, mask = calibration.warp(rgb)
        np.testing.assert_array_equal(corrected[mask], rgb[mask])
        np.testing.assert_array_equal(rgb, before)
        self.assertFalse(np.shares_memory(corrected, rgb))

    def test_unavailable_is_explicit_and_not_a_black_free_road(self):
        rgb = np.zeros((4, 5, 3), np.uint8)
        mask = np.ones((4, 5), bool)
        mask[:, :2] = False
        output = mark_unavailable(rgb, mask)
        self.assertTrue(output[:, :2].any())
        self.assertFalse(output[:, 2:].any())
        self.assertFalse(rgb.any())

    def test_missing_broken_config_is_nonfatal_and_partial_config_is_isolated(self):
        with tempfile.TemporaryDirectory() as temp:
            path = pathlib.Path(temp)/"config.json"
            self.assertEqual(len(PerspectiveCalibrations(path).errors), 2)
            for text in ("{bad", "[]", '{"version": 999}'):
                path.write_text(text)
                self.assertEqual(len(PerspectiveCalibrations(path).errors), 2)
            data = {"version": 1, "calibration_id": "test", "cameras": {"line": entry("line")}}
            path.write_text(json.dumps(data))
            loaded = PerspectiveCalibrations(path)
            self.assertIn("front", loaded.errors)
            self.assertIn("line", loaded.cameras)

    def test_topic_swap_and_excessive_sizes_rejected(self):
        for name, value in (("topic", "/other/image"), ("source_size", [10000, 24]),
                            ("output_size", [True, 24]), ("pixels_per_metre", float("nan"))):
            data = entry()
            data[name] = value
            with self.assertRaises(CalibrationError):
                CameraCalibration("front", data, "unit")

    def test_camera_info_missing_or_changed_rejected(self):
        calibration = CameraCalibration("front", entry(), "unit")
        calibration.check_info(info())
        for message in (None, info()):
            if message is not None:
                message.width = 64
            with self.assertRaises(CalibrationError):
                calibration.check_info(message)
        message = info()
        message.K = [2.]*9
        with self.assertRaises(CalibrationError):
            calibration.check_info(message)

    def test_enable_disable_and_original_ros_data_unchanged(self):
        pipeline = CameraPipeline(CvBridge(), store())
        rgb, raw = sample()
        ros_before = bytes(raw[1].data)
        pipeline.process("front", raw, ImageSettings(front_perspective=True), 1, camera_info=info())
        self.assertTrue(pipeline.images["front"]["perspective"]["applied"])
        pipeline.process("front", raw, ImageSettings(), 1.1, camera_info=info())
        self.assertFalse(pipeline.images["front"]["perspective"]["applied"])
        self.assertEqual(pipeline.images["front"]["image"].pixelColor(10, 10).red(), int(rgb[10, 10, 0]))
        self.assertEqual(bytes(raw[1].data), ros_before)

    def test_all_opencv_modes_run_after_warp_without_double_warp(self):
        pipeline = CameraPipeline(CvBridge(), store())
        rgb, raw = sample()
        for mode in range(5):
            pipeline.process("line", raw, ImageSettings(line_mode=mode, line_perspective=True), 1, camera_info=info("line"))
            _, corrected, mask = pipeline.geometry["line"]
            expected = display_rgb(process_rgb(corrected, mode))
            points = np.argwhere(mask)
            y, x = points[len(points)//2]
            self.assertEqual(pipeline.images["line"]["image"].pixelColor(int(x), int(y)).getRgb()[:3], tuple(expected[y, x]))
        self.assertEqual(pipeline.warp_counts["line"], 1)
        self.assertEqual(pipeline.images["line"]["source_version"], 1)

    def test_independent_enables_and_comparison_uses_same_frame(self):
        pipeline = CameraPipeline(CvBridge(), store())
        _, raw = sample()
        settings = ImageSettings(line_perspective=True, comparison_camera="front")
        for key in ("front", "line"):
            pipeline.process(key, raw, settings, 1, camera_info=info(key))
        self.assertFalse(pipeline.images["front"]["perspective"]["applied"])
        self.assertTrue(pipeline.images["line"]["perspective"]["applied"])
        self.assertEqual(set(pipeline.comparisons), {"front"})
        self.assertEqual(pipeline.comparisons["front"]["source_version"], 1)
        self.assertIsNotNone(pipeline.comparisons["front"]["after"])

    def test_missing_calibration_or_info_falls_back_to_original(self):
        _, raw = sample()
        for calibration, camera_info in ((PerspectiveCalibrations("/missing"), info()), (store(), None)):
            pipeline = CameraPipeline(CvBridge(), calibration)
            pipeline.process("front", raw, ImageSettings(front_perspective=True), 1, camera_info=camera_info)
            self.assertEqual(pipeline.states["front"]["state"], "live")
            self.assertEqual(pipeline.images["front"]["perspective"]["state"], "no_calibration")
            self.assertFalse(pipeline.images["front"]["perspective"]["applied"])

    def test_warp_failure_is_nonfatal_and_source_is_visible(self):
        pipeline = CameraPipeline(CvBridge(), store())
        _, raw = sample()
        with patch.object(pipeline.calibrations.get("front"), "warp", side_effect=RuntimeError("test")):
            pipeline.process("front", raw, ImageSettings(front_perspective=True), 1, camera_info=info())
        self.assertEqual(pipeline.images["front"]["perspective"]["state"], "error")
        self.assertEqual(pipeline.states["front"]["state"], "live")

    def test_tf_mismatch_falls_back_and_recovers_without_new_frame(self):
        pipeline = CameraPipeline(CvBridge(), store())
        _, raw = sample()
        settings = ImageSettings(front_perspective=True)
        pipeline.process("front", raw, settings, 1, camera_info=info(), tf_error="TF changed")
        self.assertFalse(pipeline.images["front"]["perspective"]["applied"])
        pipeline.process("front", raw, settings, 1, camera_info=info())
        self.assertTrue(pipeline.images["front"]["perspective"]["applied"])

    def test_stale_and_closed_comparison_clear_bounded_buffers(self):
        pipeline = CameraPipeline(CvBridge(), store())
        _, raw = sample()
        settings = ImageSettings(front_perspective=True, comparison_camera="front")
        pipeline.process("front", raw, settings, 1, camera_info=info())
        pipeline.process("front", raw, ImageSettings(), 1, camera_info=info())
        self.assertNotIn("front", pipeline.comparisons)
        pipeline.process("front", raw, settings, 4.1, camera_info=info())
        self.assertFalse(pipeline.geometry)
        self.assertFalse(pipeline.cache)

    def test_repeated_processing_does_not_create_a_queue(self):
        pipeline = CameraPipeline(CvBridge(), store())
        _, raw = sample()
        for version in range(1, 30):
            for key in ("front", "line"):
                pipeline.process(key, (version, raw[1], 1), ImageSettings(front_perspective=True,
                    line_perspective=True, comparison_camera="line"), 1, camera_info=info(key))
        self.assertEqual(len(pipeline.geometry), 2)
        self.assertEqual(len(pipeline.cache), 2)
        self.assertEqual(len(pipeline.comparisons), 1)
        self.assertEqual(pipeline.comparisons["line"]["source_version"], 29)


if __name__ == "__main__":
    unittest.main()
