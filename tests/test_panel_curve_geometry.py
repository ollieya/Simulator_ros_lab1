"""Offline contracts for paired metric sections, with no ROS motion path."""
import unittest

import numpy as np

from robot_panel.curve_geometry import observe_curve, pursuit_curvature
from robot_panel.lane_detection import LaneConfig
from robot_panel.perspective_correction import PerspectiveCalibrations


class CurveGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.calibration = PerspectiveCalibrations().get("line")
        cls.config = LaneConfig.load()
        cls.far = .12 + 479/cls.calibration.ppm
        cls.x, cls.y = np.meshgrid(cls.far-np.arange(480)/cls.calibration.ppm,
                                  (cls.calibration.reference_x-np.arange(640))/cls.calibration.ppm,
                                  indexing="ij")

    def scene(self, tangent=None, gap=False, opposite_order=False):
        rgb = np.zeros((480, 640, 3), np.uint8)
        for side, color in ((1, (255, 225, 0)), (-1, (255, 255, 255))):
            side = -side if opposite_order else side
            distance = np.abs(self.y-side*.125)
            if tangent is not None:
                radius = .25-side*.125
                arc = np.abs(np.hypot(self.x-tangent, self.y-.25)-radius)
                exit_distance = np.abs(self.x-tangent-radius)
                distance = np.where(self.x < tangent, distance, np.where(self.y <= .25, arc, exit_distance))
            mask = distance < .008
            if gap and side == 1:
                mask &= self.x < .40
            rgb[mask] = color
        return rgb

    def observe(self, rgb, valid=None):
        if valid is None:
            valid = np.ones(rgb.shape[:2], bool)
        return observe_curve(rgb, valid, self.calibration, self.config, self.far)[0]

    def test_straight_cannot_classify_as_tight_curve(self):
        geometry = self.observe(self.scene())
        self.assertEqual(geometry["state"], "local_pair")
        self.assertAlmostEqual(geometry["heading_change_deg"], 0.)
        self.assertTrue(all(abs(section["width_m"]-.25) < .004 for section in geometry["sections"]))

    def test_genuine_curve_and_positive_steering(self):
        geometry = self.observe(self.scene(tangent=.46))
        self.assertEqual(geometry["state"], "tight_curve")
        self.assertGreater(geometry["heading_change_deg"], 18)
        self.assertGreater(geometry["signed_curvature_m_inv"], 0)
        self.assertGreater(pursuit_curvature(geometry["sections"][-1]["center"]), 0)
        self.assertLess(pursuit_curvature((.25, -.06)), 0)
        self.assertEqual(pursuit_curvature((.25, 0)), 0)
        with self.assertRaises(ValueError):
            pursuit_curvature((.05, .01))

    def test_no_pair_with_reversed_colors_or_unavailable_boundary(self):
        self.assertEqual(self.observe(self.scene(opposite_order=True))["sections"], [])
        valid = self.y < .10
        observation = self.observe(self.scene(), valid)
        self.assertEqual(observation["state"], "unsupported")
        self.assertIsNone(observation["continuation"])

    def test_missing_paint_ends_continuation_at_last_observed_pair(self):
        observation = self.observe(self.scene(tangent=.46, gap=True))
        self.assertLess(observation["continuation"][-1][0], .40)
        self.assertEqual(observation["rejected"]["yellow_m"], [])
        self.assertNotEqual(observation["state"], "tight_curve")
