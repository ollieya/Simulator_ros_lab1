import time
import unittest
from unittest.mock import patch

import rospy
from robot_panel.command_pump import CommandPump
from robot_panel.control import ControlConfig, ManualControl


class FakePublisher:
    def __init__(self, *args, **kwargs):
        self.closed = False
        self.messages = []

    def publish(self, message):
        if self.closed:
            raise rospy.ROSException("publish() to an unregistered() handle")
        self.messages.append((message.linear.x, message.angular.z))

    def get_num_connections(self):
        return 1

    def unregister(self):
        self.closed = True


class CommandPumpTests(unittest.TestCase):
    @patch("robot_panel.command_pump.rospy.Publisher", FakePublisher)
    def test_zero_on_already_unregistered_publisher_is_safe(self):
        pump = CommandPump(ManualControl(ControlConfig()), lambda n: (True, "ready"))
        pump.publisher.unregister()
        self.assertFalse(pump.zero_now())
        self.assertFalse(pump.zero_now())

    @patch("robot_panel.command_pump.rospy.Publisher", FakePublisher)
    @patch("robot_panel.command_pump.rospy.is_shutdown", return_value=False)
    def test_stop_burst_and_repeated_stop_after_thread_finished(self, _):
        state = ManualControl(ControlConfig())
        state.set_ready(True)
        state.select_motion("forward")
        pump = CommandPump(state, lambda n: (True, "ready"))
        pump.start()
        time.sleep(0.15)
        pump.stop()
        pump.join(timeout=1)
        self.assertFalse(pump.is_alive())
        self.assertIn((0.04, 0.0), pump.publisher.messages)
        self.assertEqual(pump.publisher.messages[-3:], [(0.0, 0.0)]*3)
        pump.stop()
        state.emergency_stop()
        self.assertFalse(pump.zero_now())
        self.assertEqual(state.command(), (0, 0))


if __name__ == "__main__":
    unittest.main()
