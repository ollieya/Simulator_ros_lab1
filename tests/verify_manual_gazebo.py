"""Short UI-driven motions on the starting straight; never changes a Gazebo pose."""
import json
import math
import pathlib
import signal
import subprocess
import sys
import threading
import time
import traceback
import argparse

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication
import rospy
import rosgraph
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan
from std_srvs.srv import Empty

from robot_panel.control import ControlConfig
from robot_panel.window import PanelWindow
import robot_panel.ros_bridge as bridge_module

root = pathlib.Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser()
parser.add_argument("--remaining", action="store_true", help="Repeat only loss/reconnect/close after the first recorded run")
args = parser.parse_args()
from evidence_paths import evidence_dir
directory = evidence_dir(root,'panel')
directory.mkdir(parents=True, exist_ok=True)
app = QApplication([sys.argv[0]])
app.setQuitOnLastWindowClosed(False)
window = PanelWindow(control_config=ControlConfig(linear_speed_m_s=0.025, angular_speed_rad_s=0.15))
window.show()
monitor_log = (directory / "manual_monitor.log").open("w")
monitor = subprocess.Popen([sys.executable, str(root / "tests/manual_monitor.py")], stdout=monitor_log, stderr=subprocess.STDOUT)
original_master_check = bridge_module.master_online
lock = threading.Lock()
latest_pose = None
latest_command = None
clearance = None
initial = None
subscriptions = []
report = {"stages": [], "limits": {"linear_m_s": 0.025, "angular_rad_s": 0.15,
          "max_delta_x_m": 0.16, "max_delta_y_m": 0.04, "max_abs_yaw_rad": 0.30},
          "method": "Actual Qt button clicks, real /cmd_vel, independent Gazebo pose observations"}
started = time.monotonic()
phase_index = -1
phase_started = None
phase_pose = None
paused_by_test = False
closing_at = None
failed = False


def on_pose(message):
    global latest_pose
    if "autorace" not in message.name:
        return
    index = message.name.index("autorace")
    p, q = message.pose[index].position, message.pose[index].orientation
    velocity = message.twist[index]
    value = {"x": p.x, "y": p.y, "yaw": math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z)),
             "v_world": math.hypot(velocity.linear.x, velocity.linear.y), "w": velocity.angular.z}
    with lock:
        latest_pose = value


def on_command(message):
    global latest_command
    with lock:
        latest_command = (message.linear.x, message.angular.z)


def on_scan(message):
    global clearance
    values = [r for r in message.ranges if math.isfinite(r) and r >= message.range_min]
    if values:
        with lock:
            clearance = min(values)


def click(group, name):
    window._sync_control()
    buttons = window.motion_buttons if group == "motion" else window.turn_buttons
    assert buttons[name].isEnabled(), "Button unexpectedly disabled: " + name
    buttons[name].click()


def arc():
    click("motion", "forward")
    click("turn", "left")


def emergency_motion():
    click("motion", "forward")
    click("turn", "right")


def pause():
    global paused_by_test
    rospy.ServiceProxy("/gazebo/pause_physics", Empty)()
    paused_by_test = True


def resume():
    global paused_by_test
    rospy.ServiceProxy("/gazebo/unpause_physics", Empty)()
    paused_by_test = False


def paused_click():
    assert not any(b.isEnabled() for b in window.control_buttons)
    window.motion_buttons["forward"].click()
    window.turn_buttons["left"].click()


def offline():
    bridge_module.master_online = lambda: False  # Isolated fault injection; real ROS Master stays running.


def online():
    bridge_module.master_online = original_master_check


def switch_to_manual():
    window.mode_selector.setCurrentIndex(0)


phases = [
    ("forward", lambda: click("motion", "forward"), 1.4, (0.025, 0.0), "forward"),
    ("translation_stop", lambda: click("motion", "stop"), 0.75, (0.0, 0.0), "stopped"),
    ("backward", lambda: click("motion", "backward"), 1.4, (-0.025, 0.0), "backward"),
    ("stop_after_backward", lambda: click("motion", "stop"), 0.75, (0.0, 0.0), "stopped"),
    ("rotate_left", lambda: click("turn", "left"), 1.1, (0.0, 0.15), "left"),
    ("rotation_stop", lambda: click("turn", "straight"), 0.75, (0.0, 0.0), "stopped"),
    ("rotate_right", lambda: click("turn", "right"), 1.1, (0.0, -0.15), "right"),
    ("stop_after_right", lambda: click("turn", "straight"), 0.75, (0.0, 0.0), "stopped"),
    ("arc", arc, 1.3, (0.025, 0.15), "arc"),
    ("stop_rotation_keep_translation", lambda: click("turn", "straight"), 1.0, (0.025, 0.0), "forward"),
    ("prepare_emergency", emergency_motion, 0.7, (0.025, -0.15), "forward"),
    ("emergency_stop", lambda: window.estop_button.click(), 0.8, (0.0, 0.0), "stopped"),
    ("release_emergency_no_resume", lambda: window.release_estop_button.click(), 0.65, (0.0, 0.0), "stopped"),
    ("prepare_autonomous", lambda: click("motion", "forward"), 0.7, (0.025, 0.0), "forward"),
    ("autonomous_blocked", lambda: window.mode_selector.setCurrentIndex(1), 0.8, (0.0, 0.0), "stopped"),
    ("manual_no_resume", switch_to_manual, 0.65, (0.0, 0.0), "stopped"),
    ("prepare_pause", lambda: click("motion", "forward"), 0.7, (0.025, 0.0), "forward"),
    ("pause_clears_commands", pause, 0.8, (0.0, 0.0), "stopped"),
    ("paused_clicks_rejected", paused_click, 0.6, (0.0, 0.0), "stopped"),
    ("resume_no_motion", resume, 1.0, (0.0, 0.0), "stopped"),
    ("prepare_disconnect", lambda: click("motion", "forward"), 0.7, (0.025, 0.0), "forward"),
    ("master_loss_fault_injection", offline, 1.0, (0.0, 0.0), "stopped"),
    ("reconnect_no_motion", online, 1.1, (0.0, 0.0), "stopped"),
    ("prepare_close", lambda: click("motion", "forward"), 0.8, (0.025, 0.0), "forward"),
]
previous = None
if args.remaining:
    previous = json.loads((directory / "manual_attempt1.json").read_text())
    assert all(s["passed"] for s in previous["stages"][:21]), "Earlier motion checks have not passed"
    phases = phases[20:]
    report["previous_motion_checks"] = "evidence/panel/manual_attempt1.json"


def fail(message):
    global failed
    failed = True
    report["error"] = message
    window.bridge.emergency_stop()
    complete()


def complete():
    global closing_at
    if closing_at is not None:
        return
    bridge_module.master_online = original_master_check
    if paused_by_test:
        resume()
    closing_at = time.monotonic()
    report["closing_at"] = closing_at
    report["command_before_close"] = latest_command
    window.close()


def finalize():
    try:
        monitor.send_signal(signal.SIGINT)
        monitor.wait(timeout=8)
        observations = json.loads((directory / "manual_monitor.json").read_text())
        commands = observations["commands"]
        after = [m for m in commands if m["wall"] > closing_at]
        assert after and all(abs(m["v"])+abs(m["w"]) < 1e-9 for m in after), "Closing command was not zero"
        pose_after = [p for p in observations["poses"] if p["wall"] > closing_at+0.3]
        assert pose_after and max(p["v_world"] for p in pose_after) < 0.002, "Robot not stopped after close"
        assert max(abs(p["w"]) for p in pose_after) < 0.01
        intervals = [b["wall"]-a["wall"] for a,b in zip(commands, commands[1:])
                     if b["wall"]-a["wall"] > 0.01]
        report["command_rate_wall_hz"] = 1/(sum(intervals)/len(intervals))
        report["max_command_gap_s"] = max(intervals)
        report["zero_commands_after_close"] = len(after)
        report["closed_while_moving_and_stopped"] = bool(report["command_before_close"] and
            abs(report["command_before_close"][0])+abs(report["command_before_close"][1]) > 0)
        report["worker_stopped"] = not window.bridge.isRunning()
        report["min_lidar_clearance_m"] = min(s["range"] for s in observations["scan_minima"])
        report["initial_position"] = initial
        report["final_position"] = observations["poses"][-1]
        report["max_abs_delta_x_m"] = max(abs(p["x"]-initial["x"]) for p in observations["poses"])
        report["max_abs_delta_y_m"] = max(abs(p["y"]-initial["y"]) for p in observations["poses"])
        all_stages = (previous["stages"] if previous else []) + report["stages"]
        latest = {stage["name"]: stage for stage in all_stages}
        required = ["forward", "translation_stop", "backward", "rotate_left", "rotate_right",
                    "arc", "stop_rotation_keep_translation", "emergency_stop", "autonomous_blocked",
                    "pause_clears_commands", "paused_clicks_rejected", "resume_no_motion",
                    "master_loss_fault_injection", "reconnect_no_motion"]
        report["required_checks"] = {name: latest.get(name, {}).get("passed", False) for name in required}
        report["required_checks"]["close_while_moving"] = report["closed_while_moving_and_stopped"]
        for stage in report["stages"]:
            if stage["name"] in ("master_loss_fault_injection", "emergency_stop", "autonomous_blocked"):
                zero = next((m for m in commands if m["wall"] >= stage["start"] and abs(m["v"])+abs(m["w"]) < 1e-9), None)
                if zero:
                    stage["first_zero_after_action_s"] = zero["wall"]-stage["start"]
        report["success"] = not failed and all(s["passed"] for s in report["stages"]) and all(report["required_checks"].values())
    except Exception:
        report["success"] = False
        report["finalization_error"] = traceback.format_exc()
    monitor_log.close()
    (directory / "manual_live.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    timer.stop()
    app.quit()


def tick():
    global phase_index, phase_started, phase_pose, initial, subscriptions
    try:
        now = time.monotonic()
        if closing_at is not None:
            if not window.bridge.isRunning() and now-closing_at > 1.0:
                finalize()
            return
        if now-started > 70:
            fail("Global test deadline exceeded")
            return
        if not subscriptions and window.bridge.command_pump is not None:
            subscriptions = [rospy.Subscriber("/gazebo/model_states", ModelStates, on_pose, queue_size=1),
                             rospy.Subscriber("/cmd_vel", Twist, on_command, queue_size=5),
                             rospy.Subscriber("/scan", LaserScan, on_scan, queue_size=1)]
        with lock:
            p = dict(latest_pose) if latest_pose else None
            command = latest_command
            distance = clearance
        if phase_index == -1:
            if not window.bridge.control.snapshot()["enabled"] or p is None or distance is None:
                return
            # Wait for both actual GUI readiness and the independent recorder.
            # The worker's ready flag can precede the next GUI timer refresh.
            if not window.motion_buttons['forward'].isEnabled():return
            subscribers=rosgraph.Master('/manual_recorder_gate').getSystemState()[1]
            if not any(topic=='/cmd_vel' and any('manual_control_test_monitor' in n for n in nodes)
                       for topic,nodes in subscribers):return
            max_x, max_y, max_yaw = (0.98, 0.025, 0.15) if args.remaining else (0.90, 0.015, 0.04)
            assert 0.6 < p["x"] < max_x and abs(p["y"]+1.747) < max_y and abs(p["yaw"]) < max_yaw, "Robot not on expected starting straight"
            assert distance > 0.17, "Insufficient initial clearance"
            pubs = rosgraph.Master("/manual_test").getSystemState()[0]
            cmd_nodes = [nodes for topic,nodes in pubs if topic == "/cmd_vel"]
            assert len(cmd_nodes) == 1 and len(cmd_nodes[0]) == 1, "Another command publisher exists"
            initial = p
            phase_index = 0
        if p is not None and initial is not None:
            if abs(p["x"]-initial["x"]) > 0.16 or abs(p["y"]-initial["y"]) > 0.04 or abs(p["yaw"]) > 0.30:
                fail("Robot left the test safety envelope")
                return
            if distance is not None and distance < 0.16:
                fail("Lidar clearance below 0.16 m")
                return
        name, action, duration, expected, check = phases[phase_index]
        if phase_started is None:
            if name=='prepare_close' and not window.bridge.control.snapshot()['enabled']:
                return  # Wait for real readiness after Master reconnect; never force a disabled button.
            phase_pose = p
            phase_started = now
            action()
            return
        if now-phase_started < duration:
            return
        dx, dy = p["x"]-phase_pose["x"], p["y"]-phase_pose["y"]
        dyaw = math.atan2(math.sin(p["yaw"]-phase_pose["yaw"]), math.cos(p["yaw"]-phase_pose["yaw"]))
        matches = command is not None and all(abs(a-b) < 1e-6 for a,b in zip(command, expected))
        physical = {"forward": dx > 0.002, "backward": dx < -0.002,
                    "left": dyaw > 0.02 and math.hypot(dx,dy) < 0.003,
                    "right": dyaw < -0.02 and math.hypot(dx,dy) < 0.003,
                    "arc": dx > 0.002 and dyaw > 0.02,
                    "stopped": math.hypot(dx,dy) < 0.004 and abs(dyaw) < 0.02}[check]
        if name == "stop_rotation_keep_translation":
            physical = physical and abs(dyaw) < 0.02
        if name == "master_loss_fault_injection":
            # Polling detects loss in up to 0.5 s (+ a 0.2 s RPC timeout and 0.1 s pump tick).
            # Verify bounded reaction travel and the actual final speed, not zero travel since injection.
            physical = math.hypot(dx,dy) < 0.025*0.8+0.002 and p["v_world"] < 0.002 and abs(p["w"]) < 0.01
        if name == "autonomous_blocked":
            physical = physical and not any(b.isEnabled() for b in window.control_buttons)
            window.motion_buttons["forward"].click()
            physical = physical and window.bridge.control.command() == (0,0)
        record = {"name": name, "start": phase_started, "end": now,
                  "observed_command": command, "expected_command": expected,
                  "dx_m": dx, "dy_m": dy, "dyaw_rad": dyaw, "passed": matches and physical}
        report["stages"].append(record)
        print("{}: {}".format(name, record["passed"]), flush=True)
        if not record["passed"]:
            fail("Failed stage: " + name)
            return
        if name == "reconnect_no_motion":
            window.grab().save(str(directory / "panel_manual.png"))
        phase_index += 1
        phase_started = None
        if phase_index == len(phases):
            complete()
    except Exception:
        fail(traceback.format_exc())


timer = QTimer()
timer.timeout.connect(tick)
timer.start(50)
app.exec_()
sys.exit(0 if report.get("success") else 1)
