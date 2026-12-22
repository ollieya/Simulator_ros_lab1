"""Deterministic time synchronization, ordering and actual-gap protection; no ROS/Gazebo."""
import math
import unittest

from robot_panel.encoder_odometry import EncoderOdometry, LEFT, RIGHT
from robot_panel.encoder_sync import EncoderSynchronizer, EncoderSyncConfig


def ns(t):
    return round(t*1e9)


class EncoderSyncTests(unittest.TestCase):
    def setUp(self):
        self.est = EncoderOdometry()
        self.sync = EncoderSynchronizer(self.est)
        self.sync.on_clock(ns(1), 0)
        self.submit(1, 0, 0, 0)

    def submit(self, stamp, left, right, wall):
        return self.sync.submit([RIGHT, LEFT], [right, left], ns(stamp), wall)

    def test_small_future_waits_for_confirmation_instead_of_integrating_early(self):
        self.submit(1.1, .1, .1, .1)
        self.assertEqual(self.est.pose, (0, 0, 0))
        self.assertEqual(len(self.sync.pending), 1)
        poses, reset = self.sync.on_clock(ns(1.1), .13)
        self.assertFalse(reset)
        self.assertEqual(len(poses), 1)
        self.assertAlmostEqual(self.est.pose[0], .0033)
        self.assertEqual(self.est.errors, 0)

    def test_realistic_210ms_clock_skew_with_30ms_confirmation(self):
        self.submit(1.21, .1, .1, .1)
        self.sync.on_clock(ns(1.22), .13)
        self.assertEqual(self.est.errors, 0)
        self.assertAlmostEqual(self.est.pose[0], .0033)
        self.assertAlmostEqual(self.sync.max_wait, .03)

    def test_waiting_samples_are_sorted_without_losing_distance(self):
        self.submit(1.3, .3, .3, .1)
        self.submit(1.1, .1, .1, .2)
        self.submit(1.2, .2, .2, .25)
        poses, _ = self.sync.on_clock(ns(1.3), .3)
        self.assertEqual([p[0] for p in poses], [ns(1.1), ns(1.2), ns(1.3)])
        self.assertAlmostEqual(self.est.pose[0], .0099)
        self.assertEqual(self.est.errors, 0)
        self.assertEqual(self.est.last_arrival, .25)

    def test_delayed_curved_sequence_matches_immediate_reference_exactly(self):
        reference = EncoderOdometry()
        reference.update([LEFT, RIGHT], [0, 0], ns(1), 0)
        samples = [(1.1, .05, .1, .1), (1.2, .1, .25, .2), (1.3, .2, .35, .3)]
        for stamp,left,right,wall in samples:
            reference.update([LEFT, RIGHT], [left, right], ns(stamp), wall)
            self.submit(stamp, left, right, wall)
        self.sync.on_clock(ns(1.3), .4)
        self.assertEqual(self.est.pose, reference.pose)
        self.assertEqual(self.est.path, reference.path)

    def test_reverse_and_pure_rotation_are_preserved(self):
        self.submit(1.1, -.1, -.1, .1)
        self.submit(1.2, -.2, 0, .2)
        self.sync.on_clock(ns(1.2), .3)
        self.assertAlmostEqual(self.est.pose[0], -.0033)
        self.assertAlmostEqual(self.est.pose[1], 0)
        self.assertAlmostEqual(self.est.pose[2], .033*.2/.16)

    def test_duplicate_queued_processed_and_older_messages_never_integrate_twice(self):
        self.submit(1.1, .1, .1, .1)
        self.submit(1.1, .1, .1, .11)
        self.sync.on_clock(ns(1.1), .2)
        saved = self.est.pose
        self.submit(1.1, .1, .1, .21)
        self.submit(1.05, 900, 900, .22)
        self.sync.on_clock(ns(1.1), .23)
        self.assertEqual(self.est.pose, saved)
        self.assertEqual(self.est.accepted, 2)
        self.assertEqual(self.sync.ignored, 3)

    def test_a_clock_jump_does_not_turn_a_timely_waiting_sample_into_stale_data(self):
        self.submit(1.1, .1, .1, .1)
        self.submit(1.2, .2, .2, .2)
        self.sync.on_clock(ns(2), .3)
        self.assertAlmostEqual(self.est.pose[0], .0066)
        self.assertEqual(self.est.errors, 0)

    def test_unseen_sample_already_stale_at_arrival_is_a_real_error(self):
        self.sync.on_clock(ns(2), .1)
        self.submit(1.1, .1, .1, .2)
        self.assertTrue(self.est.needs_reset)
        self.assertEqual(self.est.pose, (0, 0, 0))

    def test_timeout_clears_unknown_interval_and_does_not_silently_resume(self):
        self.submit(1.1, .1, .1, .1)
        self.sync.expire(.56)
        self.assertEqual(len(self.sync.pending), 0)
        self.assertEqual(self.sync.timeouts, 1)
        self.sync.on_clock(ns(1.2), .57)
        self.submit(1.2, 1, 1, .58)
        self.assertEqual(self.est.pose, (0, 0, 0))
        self.assertTrue(self.est.needs_reset)

    def test_buffer_overflow_is_bounded_and_breaks_the_encoder_baseline(self):
        self.sync.config = EncoderSyncConfig(max_messages=2)
        for i in range(1, 4):
            self.submit(1+i*.1, i*.1, i*.1, i*.05)
        self.assertEqual(self.sync.overflows, 1)
        self.assertEqual(len(self.sync.pending), 0)
        self.assertIsNone(self.est.previous)
        self.assertEqual(self.sync.dropped, 3)
        self.sync.on_clock(ns(1.4), .3)
        self.submit(1.4, .4, .4, .31)
        self.assertEqual(self.est.pose, (0, 0, 0))

    def test_arrival_gap_and_ros_timestamp_gap_are_still_detected(self):
        self.sync.on_clock(ns(1.1), .7)
        self.submit(1.1, .1, .1, .71)
        self.assertTrue(self.est.needs_reset)
        self.assertEqual(self.est.pose, (0, 0, 0))
        est = EncoderOdometry()
        sync = EncoderSynchronizer(est)
        sync.on_clock(ns(2), 0)
        sync.submit([LEFT, RIGHT], [0, 0], ns(2), 0)
        sync.on_clock(ns(2.7), .1)
        sync.submit([LEFT, RIGHT], [.1, .1], ns(2.7), .1)
        self.assertTrue(est.needs_reset)
        self.assertEqual(est.pose, (0, 0, 0))

    def test_nan_missing_wheel_and_jump_still_fail(self):
        for names, positions in [([LEFT], [0]), ([LEFT, RIGHT], [math.nan, 0]),
                                 ([LEFT, RIGHT], [100, 100])]:
            est = EncoderOdometry()
            sync = EncoderSynchronizer(est)
            sync.on_clock(ns(1), 0)
            sync.submit([LEFT, RIGHT], [0, 0], ns(1), 0)
            sync.submit(names, positions, ns(1.1), .1)
            sync.on_clock(ns(1.1), .15)
            self.assertTrue(est.needs_reset)
            self.assertEqual(est.pose, (0, 0, 0))

    def test_clock_rewind_clears_pending_and_requires_new_reference(self):
        self.submit(1.1, .1, .1, .1)
        _, reset = self.sync.on_clock(ns(.1), .2)
        self.assertTrue(reset)
        self.assertEqual(len(self.sync.pending), 0)
        self.assertTrue(self.est.needs_reset)
        self.submit(.1, 0, 0, .21)
        self.assertEqual(self.est.last_stamp, ns(.1))
        self.assertEqual(self.est.pose, (0, 0, 0))
        self.assertEqual(self.sync.epochs, 1)

    def test_no_clock_at_start_waits_then_accepts_baseline(self):
        est = EncoderOdometry()
        sync = EncoderSynchronizer(est)
        sync.submit([LEFT, RIGHT], [100, 100], ns(1), 0)
        self.assertIsNone(est.last_stamp)
        sync.on_clock(ns(1), .1)
        self.assertEqual(est.pose, (0, 0, 0))
        self.assertFalse(est.needs_reset)

    def test_bad_limits_are_rejected(self):
        for kwargs in ({"wait_seconds": 0}, {"wait_seconds": 1}, {"wait_seconds": math.nan},
                       {"max_messages": 0}, {"max_messages": True}):
            with self.assertRaises(ValueError):
                EncoderSyncConfig(**kwargs)

    def test_missing_clock_at_start_has_a_bounded_wait(self):
        est = EncoderOdometry()
        sync = EncoderSynchronizer(est)
        sync.submit([LEFT, RIGHT], [0, 0], ns(1), 0)
        sync.expire(.46)
        self.assertTrue(est.needs_reset)
        self.assertEqual(sync.timeouts, 1)
        self.assertEqual(len(sync.pending), 0)

    def test_recovery_requires_explicit_reference_and_does_not_fill_the_lost_part(self):
        self.submit(1.1, .1, .1, .1)
        self.sync.expire(.56)
        for i in range(8):
            stamp, wall = 1.2+i*.1, .6+i*.1
            self.sync.on_clock(ns(stamp), wall)
            self.submit(stamp, 1, 1, wall)
        self.assertTrue(self.est.needs_reset)
        self.assertEqual(self.est.path, 0)
        self.assertTrue(self.est.set_origin(2, 3, 45, 1.3)[0])
        self.sync.on_clock(ns(2), 1.4)
        self.submit(2, 1.1, 1.1, 1.4)
        self.assertAlmostEqual(self.est.path, .0033)
        self.assertAlmostEqual(self.est.pose[0], 2+.0033/math.sqrt(2))

    def test_duplicate_packets_cannot_keep_encoder_freshness_alive(self):
        for wall in (.1, .2, .3, .4, .5, .6):
            self.submit(1, 0, 0, wall)
        self.assertEqual(self.est.snapshot(.7)["state"], "error")


if __name__ == "__main__":
    unittest.main()
