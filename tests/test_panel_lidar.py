"""LaserScan mathematics and state handling without Gazebo, ROS master or Qt."""
import math
import unittest
from types import SimpleNamespace as NS

from robot_panel.lidar_processing import (decode_scan, group_rays, project_rays, screen_coordinates,
    RigidTransform, LidarProcessor)


def scan(ranges=(1, 1, 1, 1, 1), stamp=1000000000, amin=0, inc=.01, **fields):
    result = NS(header=NS(stamp=NS(to_nsec=lambda: stamp), frame_id="base_scan"),
                angle_min=amin, angle_max=amin+(len(ranges)-1)*inc, angle_increment=inc,
                range_min=.12, range_max=3.5, ranges=ranges)
    for key,value in fields.items():
        setattr(result, key, value)
    return result


class LidarTests(unittest.TestCase):
    def test_invalid_ranges_are_excluded_without_inventing_returns(self):
        data = decode_scan(scan([float("nan"), float("inf"), -float("inf"), .1, 3.6, .12, 3.5]), 1)
        self.assertEqual([r[0] for r in data.valid_rays], [5, 6])
        self.assertEqual([r[1] for r in data.valid_rays], [.12, 3.5])

    def test_empty_and_invalid_metadata_are_rejected(self):
        for message in (scan([]), scan(angle_increment=0), scan(angle_max=99), scan(range_min=-1),
                        scan(range_max=.01), scan(angle_min=float("nan")), scan(stamp=0)):
            with self.assertRaises(ValueError):
                decode_scan(message, 1)

    def test_empty_frame_and_nonfinite_limits_are_rejected(self):
        message = scan()
        message.header.frame_id = ""
        with self.assertRaises(ValueError):
            decode_scan(message, 1)
        with self.assertRaises(ValueError):
            decode_scan(scan(range_max=float("inf")), 1)

    def test_all_mode_keeps_original_indices_and_angles(self):
        data = decode_scan(scan([1, float("nan"), 2], amin=-.2, inc=.1), 1)
        rays = group_rays(data, 1)
        self.assertEqual([r[0] for r in rays], [0, 2])
        self.assertAlmostEqual(rays[1][2], 0)

    def test_groups_five_and_ten_select_real_nearest_ray(self):
        data = decode_scan(scan([1.02, 1.01, 1, 1.03, 1.04]*2), 1)
        five, ten = group_rays(data, 5), group_rays(data, 10)
        self.assertEqual([r[0] for r in five], [2, 7])
        self.assertEqual([r[0] for r in ten], [2])
        self.assertEqual(ten[0][2], data.angle_min+2*data.angle_increment)

    def test_objects_with_large_spread_are_not_merged(self):
        data = decode_scan(scan([1, 1.01, 1.02, 3, 3.01]), 1)
        self.assertEqual([r[0] for r in group_rays(data, 5)], [0, 3])

    def test_invalid_gaps_do_not_join_surfaces(self):
        data = decode_scan(scan([1, 1.01, float("nan"), 1.02, 1.01]), 1)
        self.assertEqual([r[0] for r in group_rays(data, 5)], [0, 4])

    def test_gradual_large_spread_is_retained_and_final_partial_group_is_used(self):
        data = decode_scan(scan([1, 1.04, 1.08, 1.12, 1.16, 2, 2.01]), 1)
        self.assertEqual([r[0] for r in group_rays(data, 5)], [0, 1, 2, 3, 4, 5])

    def test_axes_scale_and_center_match_robot_coordinates(self):
        self.assertEqual(screen_coordinates(0, 0), (200, 200))
        self.assertEqual(screen_coordinates(1, 0), (200, 150))
        self.assertEqual(screen_coordinates(0, 1), (150, 200))
        self.assertEqual(screen_coordinates(-1, 0), (200, 250))
        self.assertEqual(screen_coordinates(0, -1), (250, 200))

    def test_tf_translation_and_rotation_are_applied_before_screen_projection(self):
        tf = RigidTransform((-.032, .1, .15), (0, 0, math.sin(math.pi/4), math.cos(math.pi/4)))
        point = project_rays([(0, 1, 0)], tf)[0]
        self.assertAlmostEqual(point["x"], -.032)
        self.assertAlmostEqual(point["y"], 1.1)
        self.assertAlmostEqual(point["screen_x"], 145)
        self.assertAlmostEqual(point["screen_y"], 201.6)

    def test_full_rotation_handles_a_tilted_scan_plane(self):
        tf = RigidTransform((0, 0, 0), (math.sin(math.pi/4), 0, 0, math.cos(math.pi/4)))
        x, y = tf.xy(0, 1)
        self.assertAlmostEqual(x, 0)
        self.assertAlmostEqual(y, 0)

    def test_outside_map_points_are_clipped_without_changing_scale(self):
        points = project_rays([(0, 5, 0), (1, 1, 0)], RigidTransform())
        self.assertEqual([p["index"] for p in points], [1])

    def test_invalid_transform_is_rejected(self):
        for tf in (((0, 0, 0), (0, 0, 0, 0)), ((float("nan"), 0, 0), (0, 0, 0, 1))):
            with self.assertRaises(ValueError):
                RigidTransform(*tf)

    def test_no_data_no_tf_and_no_returns_are_distinct_and_empty(self):
        proc = LidarProcessor()
        self.assertEqual(proc.snapshot(1, None, 1)["state"], "waiting")
        proc.ingest(scan(), 1)
        no_tf = proc.snapshot(1, None, 1)
        self.assertEqual(no_tf["state"], "no_tf")
        self.assertEqual(no_tf["points"], [])
        proc.ingest(scan([float("inf")]*5, stamp=1200000000), 1.2)
        no_returns = proc.snapshot(1.2, None, 1, RigidTransform())
        self.assertEqual(no_returns["state"], "no_returns")
        self.assertIsNone(no_returns["minimum_m"])

    def test_stale_arrival_ros_timestamp_and_disconnect_clear_map(self):
        proc = LidarProcessor()
        proc.ingest(scan(), 1)
        self.assertEqual(proc.snapshot(1.1, 1100000000, 1, RigidTransform())["state"], "live")
        for now, clock, online in ((2.1, 1100000000, True), (1.1, 3000000000, True),
                                   (1.1, 1100000000, False)):
            result = proc.snapshot(now, clock, 1, RigidTransform(), online=online)
            self.assertEqual(result["state"], "stale")
            self.assertEqual(result["displayed_count"], 0)

    def test_repeated_old_messages_cannot_refresh_a_stale_map(self):
        proc = LidarProcessor()
        proc.ingest(scan(), 1)
        proc.ingest(scan(), 2)
        proc.ingest(scan(stamp=900000000), 2)
        result = proc.snapshot(2.1, None, 1, RigidTransform())
        self.assertEqual(result["state"], "stale")
        self.assertEqual(result["ignored"], 2)

    def test_future_scan_does_not_poison_following_valid_timestamp(self):
        proc = LidarProcessor()
        proc.ingest(scan(stamp=9000000000), 1, 1000000000)
        self.assertEqual(proc.snapshot(1, None, 1)["state"], "invalid")
        proc.ingest(scan(stamp=1100000000), 1.1, 1100000000)
        self.assertEqual(proc.snapshot(1.1, 1100000000, 1, RigidTransform())["state"], "live")

    def test_invalid_new_scan_hides_previous_good_map_and_reset_allows_new_epoch(self):
        proc = LidarProcessor()
        proc.ingest(scan(), 1)
        proc.ingest(scan([], stamp=1100000000), 1.1)
        self.assertEqual(proc.snapshot(1.1, None, 1, RigidTransform())["points"], [])
        proc.reset()
        proc.ingest(scan(stamp=100000000), 2, 100000000)
        self.assertEqual(proc.snapshot(2, 100000000, 10, RigidTransform())["state"], "live")

    def test_negative_increment_and_unsupported_mode(self):
        data = decode_scan(scan(amin=1, inc=-.1), 1)
        self.assertAlmostEqual(data.valid_rays[-1][2], .6)
        with self.assertRaises(ValueError):
            group_rays(data, 3)


if __name__ == "__main__":
    unittest.main()
