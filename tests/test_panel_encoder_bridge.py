"""ROS message boundary tests without a ROS master, publishers, simulator or movement."""
import unittest
from unittest.mock import patch

import rospy
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState

from robot_panel.ros_bridge import RosBridge


class EncoderBridgeTests(unittest.TestCase):
    def test_origin_cannot_be_changed_until_pending_encoders_are_confirmed(self):
        bridge = RosBridge()
        with patch("robot_panel.ros_bridge.time.monotonic") as wall:
            for i in range(8):
                wall.return_value = i*.1
                stamp = rospy.Time.from_sec(1+i*.1)
                bridge._clock(Clock(clock=stamp))
                msg = JointState(name=["wheel_left_joint", "wheel_right_joint"], position=[0, 0])
                msg.header.stamp = stamp
                bridge._receive(msg, "joints")
            self.assertTrue(bridge.encoder_snapshot()["can_set_origin"])
            wall.return_value = .75
            msg.header.stamp = rospy.Time.from_sec(1.75)
            bridge._receive(msg, "joints")
            self.assertFalse(bridge.encoder_snapshot()["can_set_origin"])
            self.assertFalse(bridge.set_encoder_origin(2, 3, 45))
            wall.return_value = .8
            bridge._clock(Clock(clock=msg.header.stamp))
            self.assertTrue(bridge.set_encoder_origin(2, 3, 45))
            bridge._receive(msg, "joints")
            self.assertEqual(bridge.encoder_odometry.pose[:2], (2, 3))

    def test_every_callback_is_integrated_even_without_a_gui_snapshot(self):
        bridge = RosBridge()
        for i in range(10):
            stamp = rospy.Time.from_sec(1+i*.1)
            bridge._clock(Clock(clock=stamp))
            message = JointState(name=["wheel_right_joint", "wheel_left_joint"], position=[i*.05, i*.05])
            message.header.stamp = stamp
            bridge._receive(message, "joints")
        self.assertEqual(bridge.encoder_odometry.accepted, 10)
        self.assertAlmostEqual(bridge.encoder_odometry.pose[0], 9*.05*.033)
        self.assertIsNone(bridge.take_snapshot())
        before = bridge.encoder_odometry.pose
        ros = Odometry()
        ros.header.stamp = stamp
        ros.pose.pose.position.x = 999
        ros.pose.pose.position.y = -999
        ros.pose.pose.orientation.w = 1
        bridge._receive(ros, "odom")
        self.assertEqual(bridge.encoder_odometry.pose, before)

    def test_clock_reset_rejects_old_epoch_and_accepts_new_baseline(self):
        bridge = RosBridge()
        def receive(t, angle):
            msg = JointState(name=["wheel_left_joint", "wheel_right_joint"], position=[angle, angle])
            msg.header.stamp = rospy.Time.from_sec(t)
            bridge._receive(msg, "joints")
        bridge._clock(Clock(clock=rospy.Time.from_sec(10)))
        receive(10, 50)
        bridge._clock(Clock(clock=rospy.Time.from_sec(10.1)))
        receive(10.1, 50.05)
        before = bridge.encoder_odometry.pose
        bridge._clock(Clock(clock=rospy.Time.from_sec(.1)))
        receive(10.2, 50.10)  # Delayed old-epoch message must not become the new baseline.
        receive(.1, 0)
        self.assertEqual(bridge.encoder_odometry.last_stamp, 100000000)
        self.assertEqual(bridge.encoder_odometry.pose, before)
        self.assertTrue(bridge.encoder_odometry.needs_reset)
        self.assertEqual(bridge.comparison.snapshot(0)["state"], "waiting")
