"""Task 4 mathematics and input integrity; no ROS master or Gazebo required."""
import math
import unittest

from robot_panel.encoder_odometry import EncoderOdometry, RelativeComparison, LEFT, RIGHT


class EncoderTests(unittest.TestCase):
    def setUp(self):
        self.est = EncoderOdometry()

    def sample(self, left=0, right=0, t=1.0, now=None):
        return self.est.update([RIGHT, "other", LEFT], [right, 100, left], round(t*1e9), t if now is None else now)

    def still(self, start=1.0, left=0, right=0):
        for i in range(8):
            self.sample(left, right, start+i*.1)

    def test_absolute_angles_are_only_a_baseline(self):
        self.sample(123, -70)
        self.assertEqual(self.est.pose, (0, 0, 0))
        self.sample(123, -70, 1.1)
        self.assertEqual(self.est.path, 0)

    def test_forward_backward_and_positive_path(self):
        self.sample()
        self.sample(.05, .05, 1.1)
        self.assertAlmostEqual(self.est.pose[0], .033*.05)
        self.sample(0, 0, 1.2)
        self.assertAlmostEqual(self.est.pose[0], 0)
        self.assertAlmostEqual(self.est.path, 2*.033*.05)

    def test_pure_rotations_and_midpoint_curve(self):
        self.sample()
        self.sample(-.05, .05, 1.1)
        self.assertEqual(self.est.pose[:2], (0, 0))
        self.assertAlmostEqual(self.est.pose[2], .033*.1/.160)
        old = self.est.pose
        self.sample(0, .15, 1.2)
        ds = .033*.15/2
        da = .033*.05/.160
        self.assertAlmostEqual(self.est.pose[0], ds*math.cos(old[2]+da/2))
        self.assertAlmostEqual(self.est.pose[1], ds*math.sin(old[2]+da/2))

    def test_requested_pose_uses_current_encoders_and_heading(self):
        self.still(left=100, right=-70)
        self.assertTrue(self.est.set_origin(2, 3, 45, 1.7)[0])
        self.sample(100.05, -69.95, 1.8)
        self.assertAlmostEqual(self.est.pose[0], 2+.033*.05/math.sqrt(2))
        self.assertAlmostEqual(self.est.pose[1], 3+.033*.05/math.sqrt(2))
        self.assertAlmostEqual(self.est.snapshot(1.8)["heading_deg"], 45)

    def test_reset_zeroes_path_and_next_identical_sample_has_no_jump(self):
        self.sample()
        self.sample(.05, .05, 1.1)
        self.still(1.2, .05, .05)
        self.assertTrue(self.est.set_origin(0, 0, 0, 1.9, zero=True)[0])
        self.sample(.05, .05, 2.0)
        self.assertEqual(self.est.pose, (0, 0, 0))
        self.assertEqual(self.est.path, 0)
        self.assertEqual(self.est.snapshot(2.0)["origin"], [0, 0, 0])

    def test_reanchor_is_rejected_while_moving_or_stale(self):
        self.still()
        self.sample(.05, .05, 1.8)
        self.assertFalse(self.est.set_origin(2, 3, 45, 1.8)[0])
        self.assertFalse(self.est.set_origin(2, 3, 45, 3.0)[0])
        self.assertEqual(self.est.origin, (0, 0, 0))

    def test_heading_is_normalized_at_boundary(self):
        self.still()
        self.est.set_origin(0, 0, 180, 1.7)
        self.sample(-.05, .05, 1.8)
        heading = self.est.snapshot(1.8)["heading_deg"]
        self.assertTrue(-180 <= heading <= 180)
        self.assertLess(heading, -170)

    def test_repeats_and_older_samples_do_not_replace_baseline(self):
        self.sample()
        self.sample(.05, .05, 1.1)
        old = self.est.pose
        self.sample(500, 500, 1.1)
        self.sample(500, 500, 1.05)
        self.assertEqual(self.est.pose, old)
        self.sample(.10, .10, 1.2)
        self.assertAlmostEqual(self.est.pose[0], .0033)
        self.assertEqual(self.est.ignored, 2)

    def test_invalid_wheels_freeze_and_require_explicit_reset(self):
        for names, values in [([LEFT], [0]), ([LEFT, RIGHT], [0]),
                              ([LEFT, RIGHT], [float("nan"), 0]),
                              ([LEFT, RIGHT, LEFT], [0, 0, 0])]:
            est = EncoderOdometry()
            est.update([LEFT, RIGHT], [0, 0], 1000000000, 1)
            est.update(names, values, 1100000000, 1.1)
            est.update([LEFT, RIGHT], [.1, .1], 1200000000, 1.2)
            self.assertEqual(est.pose, (0, 0, 0))
            self.assertEqual(est.snapshot(1.2)["state"], "error")

    def test_timestamp_checks_and_jump_rejection(self):
        for stamp, clock, angles in [(0, None, [0, 0]), (2000000000, 1000000000, [0, 0]),
                                     (1100000000, 3000000000, [0, 0]),
                                     (1100000000, None, [100, 100])]:
            est = EncoderOdometry()
            est.update([LEFT, RIGHT], [0, 0], 1000000000, 1)
            est.update([LEFT, RIGHT], angles, stamp, 1.1, clock)
            self.assertEqual(est.pose, (0, 0, 0))
            self.assertEqual(est.snapshot(1.1)["state"], "error")

    def test_gap_is_not_integrated_and_valid_data_does_not_silently_resume(self):
        self.sample()
        self.sample(.5, .5, 2.0)
        self.still(2.1, .5, .5)
        self.assertEqual(self.est.pose, (0, 0, 0))
        self.assertEqual(self.est.snapshot(2.8)["state"], "error")
        self.assertTrue(self.est.set_origin(0, 0, 0, 2.8)[0])
        self.sample(.55, .55, 2.9)
        self.assertAlmostEqual(self.est.pose[0], .00165)

    def test_clock_rewind_accepts_new_epoch_without_integrating_reset(self):
        self.sample()
        self.sample(.05, .05, 1.1)
        saved = self.est.pose
        self.est.clock_reset()
        for i in range(8):
            self.sample(0, 0, .1+i*.1, now=2+i*.1)
        self.assertEqual(self.est.pose, saved)
        self.assertEqual(self.est.snapshot(2.7)["state"], "error")
        self.assertTrue(self.est.set_origin(2, 3, 45, 2.7)[0])
        self.sample(0, 0, .9, now=2.8)
        self.assertEqual(self.est.pose[:2], (2, 3))

    def test_non_finite_initial_pose_is_rejected(self):
        self.still()
        self.assertFalse(self.est.set_origin(float("nan"), 0, 0, 1.7)[0])


class ComparisonTests(unittest.TestCase):
    def test_relative_axes_ignore_translation_and_rotation_of_world_origins(self):
        comp = RelativeComparison()
        comp.add("encoder", 1000000000, (2, 3, math.pi/4), 1)
        comp.add("ros", 1000000000, (-7, 8, -math.pi/2), 1)
        comp.add("encoder", 1100000000, (2+.01/math.sqrt(2), 3+.01/math.sqrt(2), math.pi/4), 1.1)
        comp.add("ros", 1100000000, (-7, 7.99, -math.pi/2), 1.1)
        result = comp.snapshot(1.1)
        self.assertAlmostEqual(result["encoder"][0], .01)
        self.assertAlmostEqual(result["ros"][0], .01)
        for value in result["difference"]:
            self.assertAlmostEqual(value, 0)

    def test_unpaired_stale_and_reset_are_explicit(self):
        comp = RelativeComparison()
        comp.add("encoder", 1000000000, (0, 0, 0), 1)
        comp.add("ros", 2000000000, (3, 4, 0), 2)
        self.assertEqual(comp.snapshot(2)["state"], "waiting")
        comp.add("encoder", 2000000000, (.1, 0, 0), 2)
        self.assertEqual(comp.snapshot(2)["state"], "active")
        self.assertEqual(comp.snapshot(3)["state"], "stale")
        comp.reset()
        self.assertEqual(comp.snapshot(3)["state"], "waiting")


if __name__ == "__main__":
    unittest.main()
