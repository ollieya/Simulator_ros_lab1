import math
import unittest

from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState

from robot_panel.telemetry import odometry_readings, wheel_angles


class TelemetryTests(unittest.TestCase):
    def test_wheels_are_selected_by_name_with_extra_joints_and_reversed_order(self):
        message = JointState(name=["wheel_right_joint", "unrelated", "wheel_left_joint"],
                             position=[1.25, 99, -2.5])
        self.assertEqual(wheel_angles(message), {"wheel_left_joint": -2.5, "wheel_right_joint": 1.25})

    def test_missing_truncated_or_invalid_values_do_not_become_zero(self):
        message = JointState(name=["wheel_left_joint", "wheel_right_joint"], position=[float("nan")])
        self.assertEqual(wheel_angles(message), {"wheel_left_joint": None, "wheel_right_joint": None})

    def test_existing_odometry_is_decoded_without_integrating_wheels(self):
        message = Odometry()
        message.pose.pose.position.x = 3.5
        message.pose.pose.position.y = -1.2
        message.pose.pose.orientation.z = math.sin(math.pi/4)
        message.pose.pose.orientation.w = math.cos(math.pi/4)
        message.twist.twist.linear.x = -0.2
        message.twist.twist.angular.z = 0.4
        result = odometry_readings(message)
        self.assertAlmostEqual(result["heading_deg"], 90)
        self.assertEqual([result["x"], result["y"], result["linear"], result["angular"]], [3.5, -1.2, -0.2, 0.4])

    def test_invalid_quaternion_is_missing_heading(self):
        self.assertIsNone(odometry_readings(Odometry())["heading_deg"])


if __name__ == "__main__":
    unittest.main()
