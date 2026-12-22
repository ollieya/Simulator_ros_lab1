"""OpenCV image functions without ROS, Qt or Gazebo."""
import unittest
from dataclasses import FrozenInstanceError

import numpy as np

from robot_panel.image_processing import ImageSettings, DiagnosticTextBuffer, process_rgb, display_rgb


class ImageProcessingTests(unittest.TestCase):
    def test_original_preserves_rgb_and_owns_its_memory(self):
        rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
        result = process_rgb(rgb)
        np.testing.assert_array_equal(result, rgb)
        self.assertFalse(np.shares_memory(result, rgb))

    def test_gray_uses_rgb_channel_weights(self):
        colors = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
        np.testing.assert_array_equal(process_rgb(colors, 1), [[76, 150, 29]])

    def test_binary_threshold_and_endpoints(self):
        gray = np.array([[0, 126, 127, 128, 255]], dtype=np.uint8)
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
        np.testing.assert_array_equal(process_rgb(rgb, 2, 127), [[0, 0, 0, 255, 255]])
        np.testing.assert_array_equal(process_rgb(rgb, 2, 0), [[0, 255, 255, 255, 255]])
        self.assertFalse(process_rgb(rgb, 2, 255).any())

    def test_canny_finds_edges_not_a_filled_object(self):
        rgb = np.zeros((60, 80, 3), dtype=np.uint8)
        rgb[15:45, 20:60] = 255
        edges = process_rgb(rgb, 3)
        self.assertEqual(edges.shape, (60, 80))
        self.assertEqual(set(np.unique(edges)), {0, 255})
        self.assertTrue(edges.any())
        self.assertEqual(edges[30, 40], 0)
        self.assertLess(np.count_nonzero(edges), 250)

    def test_gaussian_smooths_an_impulse_and_preserves_rgb_order(self):
        rgb = np.zeros((21, 21, 3), dtype=np.uint8)
        rgb[10, 10, 0] = 255
        result = process_rgb(rgb, 4)
        self.assertTrue(0 < result[10, 10, 0] < 255)
        self.assertGreater(result[10, 11, 0], 0)
        self.assertFalse(result[:, :, 1:].any())
        self.assertEqual(rgb[10, 10, 0], 255)

    def test_all_modes_accept_nonstandard_sizes_and_readonly_noncontiguous_input(self):
        source = np.arange(37*106*3, dtype=np.uint8).reshape(37, 106, 3)[:, ::2]
        expected = source.copy()
        source.setflags(write=False)
        for mode in range(5):
            output = process_rgb(source, mode)
            self.assertEqual(output.shape[:2], (37, 53))
            self.assertEqual(output.dtype, np.uint8)
            np.testing.assert_array_equal(source, expected)

    def test_invalid_input_and_settings_are_rejected(self):
        for image in (None, np.zeros((3, 4)), np.zeros((0, 4, 3), np.uint8),
                      np.zeros((3, 4, 4), np.uint8), np.zeros((3, 4, 3), np.float32)):
            with self.assertRaises(ValueError):
                process_rgb(image)
        for kwargs in ({"front_mode": 5}, {"line_mode": -1}, {"binary_threshold": 256},
                       {"binary_threshold": True}, {"show_text": 1}):
            with self.assertRaises(ValueError):
                ImageSettings(**kwargs)

    def test_independent_settings_are_immutable(self):
        settings = ImageSettings(front_mode=0, line_mode=2, binary_threshold=150)
        self.assertEqual((settings.mode_for("front"), settings.mode_for("line")), (0, 2))
        with self.assertRaises(FrozenInstanceError):
            settings.front_mode = 4
        self.assertEqual(ImageSettings().binary_threshold, 127)

    def test_gray_display_is_rgb_without_false_colors(self):
        gray = np.array([[0, 127, 255]], dtype=np.uint8)
        rgb = display_rgb(gray)
        self.assertEqual(rgb.shape, (1, 3, 3))
        for i in range(3):
            np.testing.assert_array_equal(rgb[:, :, i], gray)

    def test_diagnostic_buffer_is_separate_per_camera_and_replaces_text(self):
        text = DiagnosticTextBuffer()
        text.prepare("front", 2, 320, 240, 42, 1234000000, 127)
        original_front = text.read("front")
        self.assertIn("Порог бинаризации: 127", original_front)
        self.assertIn("320×240 · кадр #42", original_front)
        text.prepare("line", 3, 640, 480, 100, 2000000000, 127)
        self.assertIn("Canny: 50 / 150", text.read("line"))
        self.assertEqual(text.read("front"), original_front)
        text.prepare("front", 0, 320, 240, 43, 1400000000, 255)
        self.assertFalse(any("Порог" in line for line in text.read("front")))
        self.assertEqual(len(text._text), 2)


if __name__ == "__main__":
    unittest.main()
