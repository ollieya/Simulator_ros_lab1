"""Real cv_bridge and owned Qt images; no ROS master or Gazebo needed."""
import gc
import unittest

import numpy as np
import rospy
from cv_bridge import CvBridge
from PyQt5.QtWidgets import QApplication

from robot_panel.image_processing import ImageSettings
from robot_panel.image_rendering import render_image
from robot_panel.camera_pipeline import CameraPipeline

app = QApplication.instance() or QApplication(["camera-unit-tests", "-platform", "offscreen"])


def message(rgb, encoding="rgb8"):
    image = CvBridge().cv2_to_imgmsg(rgb, encoding=encoding)
    image.header.stamp = rospy.Time.from_sec(1.25)
    return image


class CameraPipelineTests(unittest.TestCase):
    def test_qimage_owns_memory_and_rgb_is_not_bgr(self):
        rgb = np.zeros((24, 32, 3), np.uint8)
        rgb[:, :, 0] = 255
        image = render_image(rgb, (), False)
        rgb[:] = 0
        gc.collect()
        self.assertEqual(image.pixelColor(10, 10).getRgb()[:3], (255, 0, 0))

    def test_overlay_can_be_fully_removed_and_never_changes_source(self):
        rgb = np.full((240, 320, 3), 230, np.uint8)
        text = ("Фронтальная камера", "Режим 0", "320×240 · кадр #1")
        on = render_image(rgb, text, True)
        off = render_image(rgb, text, False)
        self.assertNotEqual(on, off)
        self.assertEqual(off, render_image(rgb, (), False))
        self.assertEqual(int(rgb.min()), 230)
        self.assertEqual(on.pixelColor(0, 0).red(), 45)

    def test_gray_result_converts_to_equal_rgb_channels(self):
        image = render_image(np.full((17, 31), 123, np.uint8), (), False)
        self.assertEqual(image.pixelColor(5, 5).getRgb()[:3], (123, 123, 123))

    def test_cv_bridge_converts_bgr_and_mono_messages(self):
        pipeline = CameraPipeline(CvBridge())
        bgr = np.zeros((24, 32, 3), np.uint8)
        bgr[:, :, 2] = 255
        pipeline.process("front", (1, message(bgr, "bgr8"), 1), ImageSettings(), 1)
        self.assertEqual(pipeline.images["front"]["image"].pixelColor(0, 0).getRgb()[:3], (255, 0, 0))
        mono = np.full((31, 47), 100, np.uint8)
        pipeline.process("line", (1, message(mono, "mono8"), 1), ImageSettings(), 1)
        self.assertEqual(pipeline.images["line"]["image"].pixelColor(0, 0).getRgb()[:3], (100, 100, 100))

    def test_mode_change_reprocesses_latest_frame_without_modifying_ros_data(self):
        pipeline = CameraPipeline(CvBridge())
        rgb = np.zeros((24, 32, 3), np.uint8)
        rgb[:, :, 0] = 255
        msg = message(rgb)
        before = bytes(msg.data)
        sample = (1, msg, 1)
        pipeline.process("front", sample, ImageSettings(), 1)
        pipeline.process("front", sample, ImageSettings(front_mode=1), 1.1)
        self.assertEqual(pipeline.images["front"]["image"].pixelColor(0, 0).getRgb()[:3], (76, 76, 76))
        self.assertEqual(bytes(msg.data), before)
        self.assertEqual(pipeline.images["front"]["source_version"], 1)
        self.assertEqual(pipeline.render_counts["front"], 2)

    def test_bad_frame_isolated_and_next_frame_recovers(self):
        pipeline = CameraPipeline(CvBridge())
        msg = message(np.full((24, 32, 3), 200, np.uint8))
        pipeline.process("front", (1, msg, 1), ImageSettings(), 1)
        pipeline.process("line", (1, msg, 1), ImageSettings(), 1)
        bad = message(np.zeros((24, 32, 3), np.uint8))
        bad.data = b"broken"
        pipeline.process("front", (2, bad, 1.1), ImageSettings(), 1.1)
        self.assertEqual(pipeline.states["front"]["state"], "error")
        self.assertNotIn("front", pipeline.images)
        self.assertIn("line", pipeline.images)
        pipeline.process("front", (3, msg, 1.2), ImageSettings(), 1.2)
        self.assertEqual(pipeline.states["front"]["state"], "live")

    def test_invalid_row_step_is_reported_without_stopping_the_pipeline(self):
        pipeline = CameraPipeline(CvBridge())
        msg = message(np.zeros((24, 32, 3), np.uint8))
        msg.step = 1
        pipeline.process("front", (1, msg, 1), ImageSettings(), 1)
        self.assertEqual(pipeline.states["front"]["state"], "error")
        self.assertNotIn("front", pipeline.images)

    def test_missing_stale_camera_is_empty_while_other_camera_keeps_running(self):
        pipeline = CameraPipeline(CvBridge())
        settings = ImageSettings()
        msg = message(np.zeros((24, 32, 3), np.uint8))
        pipeline.process("front", None, settings, 1)
        self.assertEqual(pipeline.states["front"]["state"], "waiting")
        pipeline.process("front", (1, msg, 1), settings, 1)
        pipeline.process("front", (1, msg, 1), settings, 4.1)
        pipeline.process("line", (2, msg, 4), settings, 4.1)
        self.assertNotIn("front", pipeline.images)
        self.assertEqual(pipeline.states["front"]["state"], "stale")
        self.assertIn("line", pipeline.images)

    def test_repeated_switching_retains_only_latest_data_for_two_cameras(self):
        pipeline = CameraPipeline(CvBridge())
        msg = message(np.zeros((24, 32, 3), np.uint8))
        for i in range(40):
            settings = ImageSettings(front_mode=i % 5, line_mode=(i+1) % 5, show_text=bool(i % 2))
            for camera in ("front", "line"):
                pipeline.process(camera, (i+1, msg, 1), settings, 1)
        self.assertEqual(len(pipeline.cache), 2)
        self.assertEqual(len(pipeline.images), 2)
        self.assertEqual(len(pipeline.text._text), 2)
        self.assertEqual(pipeline.images["line"]["source_version"], 40)


if __name__ == "__main__":
    unittest.main()
