"""Task 4: real encoder inputs and actual UI actions; Gazebo pose is safety observation only."""
import json
import math
import pathlib
import signal
import sys
import threading
import time
import traceback

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication
import rospy
import rosgraph
from gazebo_msgs.msg import ModelStates
from sensor_msgs.msg import LaserScan

from robot_panel.control import ControlConfig
from robot_panel.encoder_odometry import relative_pose
from robot_panel.window import PanelWindow

root = pathlib.Path(__file__).resolve().parents[1]
directory = root / "evidence/encoder"
directory.mkdir(parents=True, exist_ok=True)
app = QApplication([sys.argv[0]])
app.setQuitOnLastWindowClosed(False)
window = PanelWindow(control_config=ControlConfig(linear_speed_m_s=.012, angular_speed_rad_s=.10))
window.show()
lock = threading.Lock()
pose = None
clearance = None
minimum_clearance = float("inf")
subscriptions = []
started = time.monotonic()
initial_world = None
phase_index = 0
phase_start = None
phase_reading = None
phase_world = None
closing_at = None
report = {"stages": [], "trace": [], "checks": {}, "test_speeds": [.012, .10],
          "method": "Real JointState callbacks, Qt buttons; model_states only for safety and no-teleport checks"}


def model(message):
    global pose
    if "autorace" not in message.name:
        return
    i = message.name.index("autorace")
    p, q, v = message.pose[i].position, message.pose[i].orientation, message.twist[i]
    with lock:
        pose = {"x": p.x, "y": p.y, "yaw": math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z)),
                "v": math.hypot(v.linear.x, v.linear.y), "w": v.angular.z}


def scan(message):
    global clearance, minimum_clearance
    values = [v for v in message.ranges if math.isfinite(v) and message.range_min <= v <= message.range_max]
    if values:
        with lock:
            clearance = min(values)
            minimum_clearance = min(minimum_clearance, clearance)


def command(motion="stop", turn="straight"):
    for buttons, name in ((window.motion_buttons, motion), (window.turn_buttons, turn)):
        assert buttons[name].isEnabled(), "Manual control not ready"
        buttons[name].click()


def set_initial():
    assert window.encoder_card.set_button.isEnabled(), "Initial pose button not enabled at rest"
    for key, value in (("x", 2), ("y", 3), ("heading_deg", 45)):
        window.encoder_card.inputs[key].setValue(value)
    window.encoder_card.set_button.click()


def reset():
    assert window.encoder_card.reset_button.isEnabled(), "Reset button not enabled at rest"
    window.encoder_card.reset_button.click()


phases = [
    ("stationary", lambda: None, 1.1),
    ("initial_2_3_45", set_initial, .8),
    ("forward", lambda: command("forward"), 1.2),
    ("stop_forward", command, .9),
    ("backward", lambda: command("backward"), 1.2),
    ("stop_backward", command, .9),
    ("rotate_left", lambda: command("stop", "left"), .9),
    ("stop_left", command, .9),
    ("rotate_right", lambda: command("stop", "right"), .9),
    ("stop_right", command, .9),
    ("arc", lambda: command("forward", "left"), 1.2),
    ("stop_arc", command, 1.0),
    ("reset_reference", reset, .8),
    ("after_reset_no_jump", lambda: None, 1.0),
]


def finish(error=None):
    global closing_at
    if closing_at is not None:
        return
    if error:
        report["error"] = error
    report["final_encoder"] = window.bridge.encoder_snapshot()
    with lock:
        report["final_world"] = dict(pose) if pose else None
        report["minimum_clearance_m"] = minimum_clearance if math.isfinite(minimum_clearance) else None
    window.bridge.emergency_stop()
    closing_at = time.monotonic()
    window.close()


def finalize():
    report["worker_stopped"] = not window.bridge.isRunning()
    required = ["stationary", "forward", "backward", "rotate_left", "rotate_right", "arc",
                "initial_2_3_45", "reset_reference", "after_reset_no_jump"]
    records = {s["name"]: s for s in report["stages"]}
    report["checks"].update({name: records.get(name, {}).get("passed", False) for name in required})
    report["checks"]["worker_stopped"] = report["worker_stopped"]
    report["success"] = not report.get("error") and all(report["checks"].values())
    (directory / "live.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k != "trace"}, indent=2, ensure_ascii=False), flush=True)
    timer.stop()
    app.quit()


def tick():
    global subscriptions, initial_world, phase_start, phase_reading, phase_world, phase_index
    try:
        now = time.monotonic()
        if closing_at is not None:
            if not window.bridge.isRunning():
                finalize()
            return
        if now-started > 65:
            raise AssertionError("Test deadline exceeded")
        if not subscriptions and window.bridge.command_pump is not None:
            subscriptions = [rospy.Subscriber("/gazebo/model_states", ModelStates, model, queue_size=1),
                             rospy.Subscriber("/scan", LaserScan, scan, queue_size=1)]
        reading = window.bridge.encoder_snapshot()
        with lock:
            current_pose = dict(pose) if pose else None
            distance = clearance
        if initial_world is None:
            snapshot = window.last_snapshot
            if (not window.bridge.control.snapshot()["enabled"] or not reading["can_set_origin"] or
                    current_pose is None or distance is None or snapshot is None or
                    not all(h["state"] == "live" for h in snapshot["health"].values())):
                return
            publishers = rosgraph.Master("/encoder_test_check").getSystemState()[0]
            nodes = [nodes for topic,nodes in publishers if topic == "/cmd_vel"]
            assert len(nodes) == 1 and len(nodes[0]) == 1, "Multiple cmd_vel publishers"
            assert distance > .18, "Insufficient test clearance"
            assert current_pose["v"] < .002 and abs(current_pose["w"]) < .01, "Robot not initially stopped"
            initial_world = current_pose
            report["initial_world"] = initial_world
        assert reading["state"] == "active", reading["reason"]
        assert math.hypot(current_pose["x"]-initial_world["x"], current_pose["y"]-initial_world["y"]) < .035, "Test travel envelope exceeded"
        assert abs(math.atan2(math.sin(current_pose["yaw"]-initial_world["yaw"]), math.cos(current_pose["yaw"]-initial_world["yaw"]))) < .22, "Rotation envelope exceeded"
        assert distance > .16, "Obstacle clearance below test threshold"
        report["trace"].append({"wall": now, "encoder": reading, "world": current_pose})
        name, action, duration = phases[phase_index]
        if phase_start is None:
            phase_start, phase_reading, phase_world = now, reading, current_pose
            action()
            return
        if now-phase_start < duration:
            return
        a = (phase_reading["x"], phase_reading["y"], math.radians(phase_reading["heading_deg"]))
        b = (reading["x"], reading["y"], math.radians(reading["heading_deg"]))
        rel = relative_pose(b, a)
        travel = math.hypot(rel[0], rel[1])
        passed = True
        if name in ("stationary", "after_reset_no_jump"):
            passed = travel < .0005 and abs(rel[2]) < .003
        elif name == "initial_2_3_45":
            passed = abs(reading["x"]-2) < .0005 and abs(reading["y"]-3) < .0005 and abs(reading["heading_deg"]-45) < .2
            passed = passed and math.hypot(current_pose["x"]-phase_world["x"], current_pose["y"]-phase_world["y"]) < .0005
        elif name == "forward":
            passed = rel[0] > .002 and reading["x"] > phase_reading["x"] and reading["y"] > phase_reading["y"]
        elif name == "backward":
            passed = rel[0] < -.002
        elif name in ("rotate_left", "rotate_right"):
            passed = travel < .001 and (rel[2] > .02 if name == "rotate_left" else rel[2] < -.02)
        elif name == "arc":
            passed = rel[0] > .002 and abs(rel[1]) > .00005 and rel[2] > .02
        elif name == "reset_reference":
            passed = abs(reading["x"])+abs(reading["y"])+abs(math.radians(reading["heading_deg"])) < .001
            passed = passed and reading["path_m"] < .0005 and reading["origin"] == [0, 0, 0]
            passed = passed and math.hypot(current_pose["x"]-phase_world["x"], current_pose["y"]-phase_world["y"]) < .0005
        else:
            passed = current_pose["v"] < .002 and abs(current_pose["w"]) < .01
        if name in ("forward", "rotate_left", "arc"):
            blocked = (not window.encoder_card.set_button.isEnabled() and
                       not window.encoder_card.reset_button.isEnabled() and
                       not window.bridge.set_encoder_origin(99, 99, 0))
            report["checks"]["reanchor_blocked_"+name] = blocked
            passed = passed and blocked
        comparison = reading["comparison"]
        if name == "stop_arc":
            passed = passed and comparison["state"] == "active"
            error = comparison["difference"]
            report["relative_comparison"] = comparison
            report["checks"]["relative_comparison"] = math.hypot(*error[:2]) < .003 and abs(error[2]) < 1.0
            window.encoder_card.setFocus()
            window.scroll.ensureWidgetVisible(window.encoder_card)
            window.grab().save(str(directory / "panel_encoder.png"))
        record = {"name": name, "passed": passed, "relative": [rel[0], rel[1], math.degrees(rel[2])],
                  "encoder": reading, "world": current_pose}
        report["stages"].append(record)
        print(name+": "+str(passed), flush=True)
        assert passed, "Failed stage: "+name
        phase_index += 1
        phase_start = None
        if phase_index == len(phases):
            report["checks"]["cameras_and_telemetry_preserved"] = all(v.render_count > 3 for v in window.camera_views.values())
            report["checks"]["integration_not_limited_to_gui_rate"] = reading["accepted"] > window.refresh_count
            finish()
    except Exception:
        finish(traceback.format_exc())


signal.signal(signal.SIGINT, lambda *_: finish("Interrupted"))
signal.signal(signal.SIGTERM, lambda *_: finish("Terminated"))
timer = QTimer()
timer.timeout.connect(tick)
timer.start(50)
app.exec_()
sys.exit(0 if report.get("success") else 1)
