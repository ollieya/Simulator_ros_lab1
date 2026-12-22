import math
from pathlib import Path
import unittest

import numpy as np

from robot_panel.curve_safety import collision_rectangles, footprint_clearance, lane_offset, ray_status, swept_sector
from robot_panel.lane_controller import LaneControllerConfig, lidar_corridor
from robot_panel.lidar_processing import RigidTransform


class CurveSafetyTests(unittest.TestCase):
    def setUp(self):
        self.scan = dict(angle_min=0., angle_max=2*math.pi, angle_increment=2*math.pi/359,
                         range_min=.12, range_max=3.5, frame="base_scan",
                         arrived=1., stamp_ns=1000000000, ranges=["inf"]*360)
        self.tf = RigidTransform((-.032, 0., .172))
        self.config = LaneControllerConfig.load()

    def proposal(self, **kwargs):
        options = dict(now=1., clock_ns=1000000000, gazebo_no_return=True)
        options.update(kwargs)
        return swept_sector(self.scan, self.tf, .01, 1/.252, **options)

    def legacy(self):
        distances, states = ray_status(self.scan)
        points = [self.tf.xy(d*math.cos(a), d*math.sin(a)) for d, a in zip(
            distances[states["return_in_range"]], np.flatnonzero(states["return_in_range"])*self.scan["angle_increment"])]
        return lidar_corridor(dict(state="live", arrived=1., stamp_ns=1000000000, safety_points=points),
                              1., 1000000000, .01, .01/.252, self.config)

    def test_no_return_requires_explicit_semantics(self):
        self.assertFalse(self.legacy()["clear"])
        self.assertTrue(self.proposal()["clear"])
        self.assertFalse(self.proposal(gazebo_no_return=False)["clear"])

    def test_close_echo_blocks_both(self):
        self.scan["ranges"] = [1.5]*360
        self.scan["ranges"][40] = .15
        self.assertFalse(self.legacy()["clear"])
        self.assertEqual(self.proposal()["reason"], "obstacle")

    def test_collision_sweep_keeps_close_echo_and_unknown_scan(self):
        body = {'body':[-.102,-.07,.052,.07]}
        self.scan['ranges'][0]=.15
        self.assertEqual(self.proposal(rectangles=body)['reason'],'obstacle')
        self.scan['ranges'][0]='nan'
        self.assertEqual(self.proposal(rectangles=body)['reason'],'unknown coverage')
        self.assertFalse(self.proposal(rectangles={})['clear'])

    def test_rear_returns_cannot_mask_missing_forward_data(self):
        self.scan["ranges"][0:20] = ["nan"]*20
        self.scan["ranges"][100:250] = [1.5]*150
        self.assertTrue(self.legacy()["clear"])
        result = self.proposal()
        self.assertFalse(result["clear"])
        self.assertEqual(result["unknown_indices"], list(range(20)))

    def test_scan_categories_and_too_close_returns(self):
        self.scan["ranges"][:5] = ["-inf", "nan", .08, 4., .13]
        _, statuses = ray_status(self.scan)
        self.assertEqual({k: int(v.sum()) for k, v in statuses.items()},
                         dict(return_in_range=1, below_range=1, above_range=1, no_return=355, too_close=1, invalid=1))
        self.assertEqual(self.proposal()["reason"], "obstacle")

    def test_staleness_tf_grid_and_preview_limits(self):
        self.assertEqual(self.proposal(now=1.61)["reason"], "stale")
        self.assertEqual(self.proposal(clock_ns=1600000001)["reason"], "stale")
        for speed, curvature in ((.011, 0.), (.01, 5.)):
            self.assertFalse(swept_sector(self.scan, self.tf, speed, curvature, now=1.,
                                          clock_ns=1000000000, gazebo_no_return=True)["clear"])
        self.tf = RigidTransform(rotation=(.05, 0., 0., .99))
        self.assertEqual(self.proposal()["reason"], "nonplanar scan TF")
        self.tf = RigidTransform((-.15, 0., .172))
        self.assertEqual(self.proposal()["reason"], "scan origin or minimum range incompatible with guard")
        self.scan["ranges"].pop()
        self.assertEqual(self.proposal()["reason"], "incomplete or invalid angular grid")

    def test_complete_collision_footprint_and_uncertainty(self):
        urdf = Path(__file__).resolve().parents[1]/"evidence/robot_stage1.urdf"
        rectangles = collision_rectangles(urdf.read_text())
        self.assertEqual(len(rectangles), 6)
        self.assertTrue(np.allclose(rectangles["base_link/0"], [-.102, -.07, .038, .07]))
        radius = .252
        p = [radius/math.sqrt(2), radius*(1-1/math.sqrt(2)), math.pi/4]
        ideal = footprint_clearance(rectangles, [p], radius, .25, .01, 0., 0.)
        self.assertTrue(ideal["fits"])
        self.assertGreater(ideal["geometric_margin_m"], .018)
        self.assertLess(ideal["geometric_margin_m"], .025)
        self.assertFalse(footprint_clearance(rectangles, [p], radius, .25, .01, .03, 0.)["fits"])
        self.assertFalse(footprint_clearance(rectangles, [[.04, .08, 0.]], radius, .25, .01, 0., 0.)["fits"])
        with self.assertRaises(ValueError):
            footprint_clearance(rectangles, [[0., 0., math.nan]], radius, .25, .01, 0., 0.)

    def test_offset_sign_at_both_tangents(self):
        values = lane_offset([[-.1, .02], [-.1, -.02], [.232, .35], [.272, .35]], .252)
        self.assertTrue(np.allclose(values, [.02, -.02, .02, -.02]))
