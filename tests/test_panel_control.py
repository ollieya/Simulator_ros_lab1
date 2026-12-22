import math
import unittest

from robot_panel.control import BURGER_MAX_LINEAR, ControlConfig, ManualControl


class ManualControlTests(unittest.TestCase):
    def setUp(self):
        self.state = ManualControl(ControlConfig())
        self.state.set_ready(True)

    def test_independent_latched_components_and_component_stops(self):
        self.state.select_motion("forward")
        self.state.select_turn("left")
        self.assertEqual(self.state.command(), (0.04, 0.2))
        self.assertEqual(self.state.command(), (0.04, 0.2))
        self.state.select_turn("straight")
        self.assertEqual(self.state.command(), (0.04, 0.0))
        self.state.select_turn("right")
        self.state.select_motion("stop")
        self.assertEqual(self.state.command(), (0.0, -0.2))
        self.state.select_motion("backward")
        self.assertEqual(self.state.command(), (-0.04, -0.2))

    def test_emergency_stop_requires_explicit_release_and_new_command(self):
        self.state.select_motion("forward")
        self.state.emergency_stop()
        self.assertEqual(self.state.command(), (0, 0))
        self.assertFalse(self.state.select_motion("forward"))
        self.state.release_estop()
        self.assertEqual(self.state.command(), (0, 0))
        self.assertTrue(self.state.select_motion("backward"))

    def test_disconnect_and_reconnect_never_restore_motion(self):
        self.state.select_motion("forward")
        self.state.select_turn("left")
        self.state.set_ready(False, "disconnected")
        self.assertEqual(self.state.command(), (0, 0))
        self.assertFalse(self.state.select_turn("right"))
        self.state.set_ready(True)
        self.assertEqual(self.state.command(), (0, 0))

    def test_mode_switch_clears_commands_and_blocks_autonomy(self):
        self.state.select_motion("forward")
        self.state.set_mode("autonomous")
        self.assertFalse(self.state.select_turn("left"))
        self.assertEqual(self.state.command(), (0, 0))
        self.state.set_mode("manual")
        self.assertEqual(self.state.command(), (0, 0))

    def test_config_rejects_overspeed_nonfinite_and_bad_types(self):
        for arguments in ({"linear_speed_m_s": 0.23}, {"angular_speed_rad_s": 2.85},
                          {"linear_speed_m_s": -1}, {"linear_speed_m_s": math.nan},
                          {"publish_hz": 0}, {"angular_speed_rad_s": True}):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                ControlConfig(**arguments)

    def test_combined_command_respects_wheel_speed_limit(self):
        state = ManualControl(ControlConfig(linear_speed_m_s=0.22, angular_speed_rad_s=2.84))
        state.set_ready(True)
        state.select_motion("forward")
        state.select_turn("left")
        v, w = state.command()
        self.assertLessEqual(abs(v)+0.08*abs(w), BURGER_MAX_LINEAR+1e-12)


if __name__ == "__main__":
    unittest.main()
