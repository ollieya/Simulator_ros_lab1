"""Synthetic unit fixtures test colour, geometry and negative cases, not track accuracy."""
import copy
import json
import pathlib
import tempfile
import time
import unittest

import cv2
import numpy as np

from robot_panel.image_processing import ImageSettings
from robot_panel.lane_detection import (LaneConfig, LaneDetector, color_masks, draw_lane_overlay,
                                         DEFAULT_CONFIG)


def configuration():
    return json.loads(DEFAULT_CONFIG.read_text())


def road(width=320, height=240, left=True, right=True, curve=False):
    image = np.zeros((height, width, 3), np.uint8)
    rows = np.arange(height)
    shift = .10*width*((rows/(height-1)-.5)**2) if curve else np.zeros(height)
    for enabled, x, color in ((left, .30*width, (255, 255, 0)), (right, .70*width, (255, 255, 255))):
        if enabled:
            points = np.column_stack((x+shift, rows)).astype(np.int32)
            cv2.polylines(image, [points], False, color, max(3, round(width*.02)))
    return image


def detect(image, detector=None):
    return (detector or LaneDetector()).detect(image, "line", "bev", np.ones(image.shape[:2], bool))


class LaneDetectionTests(unittest.TestCase):
    def test_rgb_to_hsv_and_independent_colour_masks(self):
        rgb = np.array([[[255, 255, 0], [255, 255, 255], [255, 0, 0], [0, 0, 255]]], np.uint8)
        self.assertEqual(int(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[0, 0, 0]), 30)
        data = configuration()
        data["morphology"].update(open_iterations=0, close_iterations=0)
        masks = color_masks(rgb, LaneConfig(data), np.ones((1, 4), bool))
        np.testing.assert_array_equal(masks["yellow"], [[255, 0, 0, 0]])
        np.testing.assert_array_equal(masks["white"], [[0, 255, 0, 0]])

    def test_isolated_noise_is_removed(self):
        image = road()
        image[100, 160] = (255, 255, 0)
        frame = detect(image)
        self.assertEqual(frame.yellow_mask[100, 160], 0)
        self.assertEqual(frame.result["state"], "detected")

    def test_two_boundaries_positions_width_offset_and_direction(self):
        result = detect(road()).result
        self.assertEqual(result["state"], "detected")
        self.assertAlmostEqual(result["left"]["position_x"], 96, delta=.6)
        self.assertAlmostEqual(result["right"]["position_x"], 224, delta=.6)
        self.assertAlmostEqual(result["width_px"], 128, delta=1)
        self.assertAlmostEqual(result["offset_px"], .5, delta=1)
        self.assertAlmostEqual(result["direction_deg"], 0, delta=.2)
        self.assertTrue(result["sections"])
        self.assertIsNone(result["metric_values"])
        self.assertGreater(result["quality"], .9)

    def test_curved_boundaries_have_bounded_polynomial_observations(self):
        result = detect(road(curve=True)).result
        self.assertEqual(result["state"], "detected")
        self.assertLessEqual(len(result["left"]["points"]), 128)
        self.assertLessEqual(len(result["center_points"]), 32)
        self.assertGreater(abs(result["direction_deg"]), 1)
        self.assertGreater(abs(result["left"]["coefficients"][0]), 1)

    def test_invalid_pair_width_has_no_center(self):
        data = configuration()
        data["profiles"]["line"]["bev"]["width_ratio"] = [.6, .9]
        result = detect(road(), LaneDetector(LaneConfig(data))).result
        self.assertEqual(result["state"], "unreliable")
        self.assertIsNone(result["center"])
        self.assertIsNone(result["offset_px"])

    def test_one_boundary_never_invents_the_other_or_lane_center(self):
        for left, right in ((True, False), (False, True)):
            result = detect(road(left=left, right=right)).result
            self.assertEqual(result["state"], "partial")
            self.assertIsNone(result["center"])
            self.assertEqual(result["left"]["state"], "detected" if left else "missing")
            self.assertEqual(result["right"]["state"], "detected" if right else "missing")

    def test_blank_frame_has_no_old_values(self):
        detector = LaneDetector()
        self.assertEqual(detect(road(), detector).result["state"], "detected")
        result = detect(np.zeros((240, 320, 3), np.uint8), detector).result
        self.assertEqual(result["state"], "missing")
        self.assertIsNone(result["width_px"])
        self.assertFalse(result["left"]["points"])

    def test_roi_excludes_white_without_modifying_image(self):
        data = configuration()
        data["profiles"]["line"]["bev"]["roi"] = [[.1, .1], [.45, .1], [.45, .95], [.1, .95]]
        image = road()
        before = image.copy()
        frame = detect(image, LaneDetector(LaneConfig(data)))
        self.assertEqual(frame.result["state"], "partial")
        self.assertFalse(frame.white_mask.any())
        np.testing.assert_array_equal(image, before)

    def test_invalid_bev_pixels_are_excluded_even_after_morphology(self):
        image = road()
        valid = np.ones(image.shape[:2], bool)
        valid[:, 70:120] = False
        frame = LaneDetector().detect(image, "line", "bev", valid)
        self.assertEqual(frame.result["state"], "partial")
        self.assertFalse(frame.yellow_mask[~valid].any())
        self.assertFalse(frame.roi_mask[~valid].any())

    def test_bev_requires_matching_mask_and_original_rejects_bev_mask(self):
        detector = LaneDetector()
        for mask in (None, np.ones((240, 319), bool), np.ones((240, 320), np.uint8)):
            with self.assertRaises(ValueError):
                detector.detect(road(), "line", "bev", mask)
        with self.assertRaises(ValueError):
            detector.detect(road(), "line", "original", np.ones((240, 320), bool))

    def test_actual_reference_is_not_assumed_to_be_image_center(self):
        result = LaneDetector().detect(road(), "line", "bev", np.ones((240, 320), bool), reference_x=140).result
        self.assertAlmostEqual(result["offset_px"], 20, delta=.5)
        self.assertEqual(result["reference"]["x"], 140)

    def test_boundary_at_invalid_reference_pixel_is_not_confirmed(self):
        image = road()
        valid = np.ones(image.shape[:2], bool)
        reference_y = round(239*.8)
        # Keep adjacent paint visible; the fitted centre itself lies in an unavailable hole.
        valid[reference_y, 96] = False
        result = LaneDetector().detect(image, "line", "bev", valid).result
        self.assertNotEqual(result["left"]["state"], "detected")
        self.assertIsNone(result["center"])

    def test_invalid_settings_rejected_at_load_without_crashing_detector(self):
        variants = []
        data = configuration()
        data["hsv"]["yellow"]["upper"][0] = 180
        variants.append(data)
        data = configuration()
        data["morphology"]["kernel"] = 4
        variants.append(data)
        data = configuration()
        data["candidates"]["minimum_quality"] = float("nan")
        variants.append(data)
        data = configuration()
        data["profiles"]["line"]["bev"]["roi"] = [[0, 0]]*4
        variants.append(data)
        for data in variants:
            with self.assertRaises(ValueError):
                LaneConfig(data)
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory)/"bad.json"
            for text in ("{broken", "[]", '{"version": 999}'):
                path.write_text(text)
                self.assertIsNotNone(LaneDetector(path=path).error)
            self.assertIsNotNone(LaneDetector(path=path.with_name("missing.json")).error)

    def test_resolutions_and_readonly_input(self):
        for width, height in ((160, 120), (320, 240), (640, 480), (400, 300)):
            image = road(width, height)
            image.setflags(write=False)
            result = detect(image).result
            self.assertEqual(result["state"], "detected")
            self.assertAlmostEqual(result["width_px"]/width, .4, delta=.015)

    def test_wide_colour_blob_is_not_a_boundary(self):
        image = np.zeros((240, 320, 3), np.uint8)
        image[30:230, 30:130] = (255, 255, 0)
        result = detect(image).result
        self.assertEqual(result["left"]["state"], "unreliable")
        self.assertIsNone(result["center"])

    def test_comparable_multiple_yellow_candidates_are_ambiguous(self):
        image = road(right=False)
        cv2.line(image, (140, 0), (140, 239), (255, 255, 0), 7)
        result = detect(image).result
        self.assertEqual(result["left"]["state"], "unreliable")
        self.assertIn("кандидатов", result["left"]["reason"])

    def test_draw_overlay_never_changes_source_and_rejects_coordinate_mixing(self):
        image = road()
        frame = detect(image)
        expected = image.copy()
        rendered = draw_lane_overlay(image, frame)
        self.assertFalse(np.array_equal(rendered, image))
        np.testing.assert_array_equal(image, expected)
        np.testing.assert_array_equal(rendered[~frame.roi_mask], image[~frame.roi_mask])
        with self.assertRaises(ValueError):
            draw_lane_overlay(np.zeros((480, 640, 3), np.uint8), frame)

    def test_lane_settings_are_independent_of_modes_and_text(self):
        settings = ImageSettings(front_mode=3, show_text=True, lane_enabled=True, lane_source="original", lane_overlay=False)
        self.assertTrue(settings.lane_enabled)
        self.assertFalse(settings.lane_overlay)
        for kwargs in ({"lane_enabled": 1}, {"lane_overlay": 1}, {"lane_camera": "other"},
                       {"lane_source": "gray"}, {"lane_debug": "unknown"}):
            with self.assertRaises(ValueError):
                ImageSettings(**kwargs)


if __name__ == "__main__":
    unittest.main()
