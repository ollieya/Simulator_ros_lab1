"""Real encoders/cameras/OpenCV/lidar, bounded motion and isolated clock fault delivery."""
import argparse
import copy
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
import rosgraph
import rospy
from gazebo_msgs.msg import ModelStates
from sensor_msgs.msg import LaserScan
from rosgraph_msgs.msg import Clock
from std_srvs.srv import Empty

from robot_panel.control import ControlConfig
from robot_panel.encoder_odometry import relative_pose
from robot_panel.encoder_sync import EncoderSyncConfig
from robot_panel.window import PanelWindow
from clock_delay_relay import ClockDelayRelay

parser = argparse.ArgumentParser()
parser.add_argument("--motion", action="store_true")
args = parser.parse_args()
root = pathlib.Path(__file__).resolve().parents[1]
from evidence_paths import evidence_dir
directory = evidence_dir(root,'encoder_sync')
directory.mkdir(parents=True, exist_ok=True)
app = QApplication([sys.argv[0]])
app.setQuitOnLastWindowClosed(False)
window = PanelWindow(control_config=ControlConfig(linear_speed_m_s=.012 if args.motion else 0,
                                                 angular_speed_rad_s=.10 if args.motion else 0))
window.show()
report = {"checks": {}, "stages": [], "motion_requested": args.motion,
          "method": "Real JointState streams; delayed local clock subscription, no fake global time publisher"}
started = time.monotonic()
relay = None
subscriptions = []
lock = threading.Lock()
world = None
clearance = None
minimum = float("inf")
initial = None
motion_allowed = False
phase_index = -1
phase_started = None
phase_own = None
phase_world = None
phase_stats = None
closing_at = None
paused_by_test = False
reference = None
normal_pose = None


def on_world(message):
    global world
    if "autorace" not in message.name:
        return
    i = message.name.index("autorace")
    p, q, v = message.pose[i].position, message.pose[i].orientation, message.twist[i]
    with lock:
        world = {"x": p.x, "y": p.y, "yaw": math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z)),
                 "v": math.hypot(v.linear.x, v.linear.y), "w": v.angular.z}


def on_scan(message):
    global clearance, minimum
    values = [v for v in message.ranges if math.isfinite(v) and message.range_min <= v <= message.range_max]
    if values:
        with lock:
            clearance = min(values)
            minimum = min(minimum, clearance)


def command(motion="stop", turn="straight"):
    for buttons, name in ((window.motion_buttons, motion), (window.turn_buttons, turn)):
        assert buttons[name].isEnabled(), "Control not ready"
        buttons[name].click()


def reset_reference():
    reading=window.bridge.encoder_snapshot()
    window.encoder_card.update_reading(reading)
    if not window.encoder_card.reset_button.isEnabled():return False
    window.encoder_card.reset_button.click()
    after=window.bridge.encoder_snapshot()
    accepted=after['revision']==reading['revision']+1
    if not accepted:report.setdefault('unaccepted_reset_clicks',[]).append(dict(wall=time.monotonic(),before=reading,after=after))
    return accepted


def begin_delay():
    global reference
    with window.bridge._estimator_lock:
        reference = copy.deepcopy(window.bridge.encoder_odometry)
    relay.set_delay(.25)


def replay_check():
    with window.bridge._estimator_lock:
        actual = copy.deepcopy(window.bridge.encoder_odometry)
        last_stamp = window.bridge.encoder_sync.last_dispatched
        entries = [e for e in window.bridge.encoder_timing_trace if e["kind"] == "joints"
                   and reference.last_stamp < e["stamp_ns"] <= last_stamp]
    frames = {e["stamp_ns"]: e for e in entries}
    for stamp,e in sorted(frames.items()):
        reference.update(e["names"], e["positions"], stamp, max(e["arrival_wall"], reference.last_arrival))
    errors = [abs(a-b) for a,b in zip(reference.pose, actual.pose)]
    report["delayed_motion_replay"] = {"frames": len(frames), "pose_error": errors,
                                      "path_error": abs(reference.path-actual.path)}
    assert frames and not reference.needs_reset and max(errors) < 1e-10
    assert abs(reference.path-actual.path) < 1e-10


def duplicate_old():
    with window.bridge._lock:
        msg = copy.deepcopy(window.bridge._raw["joints"][1])
    window.bridge._receive(msg, "joints")
    old = copy.deepcopy(msg)
    t = max(1, old.header.stamp.to_nsec()-100000000)
    old.header.stamp = rospy.Time(t//1000000000, t % 1000000000)
    window.bridge._receive(old, "joints")


def overflow():
    with window.bridge._estimator_lock:
        window.bridge.encoder_sync.config = EncoderSyncConfig(max_messages=2)
    relay.set_delay(.3)


def restore_defaults():
    with window.bridge._estimator_lock:
        window.bridge.encoder_sync.config = EncoderSyncConfig()
    relay.set_delay(0)


def pause():
    global paused_by_test
    rospy.ServiceProxy("/gazebo/pause_physics", Empty)()
    paused_by_test = True


def resume():
    global paused_by_test
    rospy.ServiceProxy("/gazebo/unpause_physics", Empty)()
    paused_by_test = False


def invalid_wheel(jump=False):
    with window.bridge._lock:
        msg = copy.deepcopy(window.bridge._raw["joints"][1])
    with window.bridge._estimator_lock:
        stamp = window.bridge.encoder_sync.clock_ns+1
    msg.header.stamp = rospy.Time(stamp//1000000000, stamp % 1000000000)
    positions = list(msg.position)
    i = msg.name.index("wheel_left_joint")
    positions[i] = positions[i]+100 if jump else float("nan")
    msg.position = positions
    window.bridge._receive(msg, "joints")


def epoch_reset():
    # Only this panel's clock input; no reset_simulation and no model relocation.
    window.bridge._clock(Clock(clock=rospy.Time(0)))


phases = [
    ("stationary_opencv_lidar", lambda: None, 1.5, "normal"),
    ("forward", lambda: command("forward"), 1.2, "forward"),
    ("stop_forward", command, .9, "stop"),
    ("backward", lambda: command("backward"), 1.2, "backward"),
    ("stop_backward", command, .9, "stop"),
    ("rotate_left", lambda: command("stop", "left"), .9, "left"),
    ("stop_left", command, .9, "stop"),
    ("rotate_right", lambda: command("stop", "right"), .9, "right"),
    ("stop_right", command, .9, "stop"),
    ("arc", lambda: command("forward", "left"), 1.2, "arc"),
    ("stop_arc", command, .9, "stop"),
    ("delay_250ms", begin_delay, 1.0, "normal"),
    ("delayed_forward", lambda: command("forward"), 1.2, "forward"),
    ("delayed_stop", command, .9, "stop"),
    ("clock_caught_up", lambda: relay.set_delay(0), .6, "replay"),
    ("duplicate_and_old", duplicate_old, .6, "duplicates"),
    ("short_pause", pause, .25, "hold"),
    ("short_resume", resume, .8, "normal"),
    ("overflow", overflow, .55, "overflow"),
    ("overflow_restore", restore_defaults, .9, "fault"),
    ("recover_overflow", reset_reference, .6, "normal"),
    ("clock_timeout", lambda: relay.set_delay(.7), .8, "timeout"),
    ("timeout_restore", lambda: relay.set_delay(0), .9, "fault"),
    ("recover_timeout", reset_reference, .6, "normal"),
    ("invalid_wheel", invalid_wheel, .7, "fault"),
    ("recover_invalid", reset_reference, .6, "normal"),
    ("wheel_jump", lambda: invalid_wheel(True), .7, "fault"),
    ("recover_jump", reset_reference, .6, "normal"),
    ("long_pause", pause, .9, "fault"),
    ("long_resume", resume, .9, "fault"),
    ("recover_pause", reset_reference, .6, "normal"),
    ("clock_epoch_reset", epoch_reset, .8, "epoch"),
    ("recover_epoch", reset_reference, .8, "normal"),
]


def finish(error=None):
    global closing_at
    if closing_at is not None:
        return
    if error:
        report["error"] = error
    window.bridge.emergency_stop()
    if relay is not None:
        restore_defaults()
    if paused_by_test:
        resume()
    report["final_encoder"] = window.bridge.encoder_snapshot()
    report["recent_waits"] = list(window.bridge.encoder_sync.recent_waits)
    with lock:
        report["final_world"] = world
        report["min_clearance_m"] = minimum if math.isfinite(minimum) else None
    closing_at = time.monotonic()
    window.close()


def finalize():
    report["checks"]["worker_stopped"] = not window.bridge.isRunning()
    report["success"] = not report.get("error") and all(report["checks"].values())
    (directory / "live.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    timer.stop()
    app.quit()


def tick():
    global relay, subscriptions, initial, motion_allowed, phase_index, phase_started, phase_own, phase_world, phase_stats
    try:
        now = time.monotonic()
        if closing_at is not None:
            if not window.bridge.isRunning():
                finalize()
            return
        if now-started > 125:
            raise AssertionError("Test deadline exceeded")
        if relay is None and window.bridge.command_pump is not None:
            relay = ClockDelayRelay(window.bridge)
            subscriptions = [rospy.Subscriber("/gazebo/model_states", ModelStates, on_world, queue_size=1),
                             rospy.Subscriber("/scan", LaserScan, on_scan, queue_size=1)]
            window.image_controls.camera_modes["front"].setCurrentIndex(3)
            window.image_controls.camera_modes["line"].setCurrentIndex(3)
            window.image_controls.show_text.setChecked(True)
        if relay is not None:
            relay.flush()
        reading = window.bridge.encoder_snapshot()
        with lock:
            current = dict(world) if world else None
            distance = clearance
        if phase_index == -1:
            if (relay is None or current is None or distance is None or window.last_snapshot is None
                or not all(v.render_count > 3 for v in window.camera_views.values())
                or not window.bridge.control.snapshot()["enabled"] or not reading["can_set_origin"]
                or not window.encoder_card.reset_button.isEnabled()):
                return
            pubs = rosgraph.Master("/encoder_sync_test").getSystemState()[0]
            nodes = [nodes for topic,nodes in pubs if topic == "/cmd_vel"]
            assert len(nodes) == 1 and len(nodes[0]) == 1, "Multiple cmd_vel publishers"
            if not reset_reference():return
            initial = current
            motion_allowed = bool(args.motion and distance > .20 and current["v"] < .002 and abs(current["w"]) < .01
                and .6 < current["x"] < 1.1 and abs(current["y"]+1.747) < .12 and abs(current["yaw"]) < .6)
            report["motion_safety"] = {"allowed": motion_allowed, "initial_world": initial, "clearance": distance}
            phase_index = 0
        assert math.hypot(current["x"]-initial["x"], current["y"]-initial["y"]) < .05, "Travel limit exceeded"
        assert abs(math.atan2(math.sin(current["yaw"]-initial["yaw"]), math.cos(current["yaw"]-initial["yaw"]))) < .25
        assert distance > .16, "Clearance too small"
        name, action, duration, check = phases[phase_index]
        if check in ("forward", "backward", "left", "right", "arc") and not motion_allowed:
            report["stages"].append({"name": name, "skipped": "No --motion or starting safety conditions not met"})
            phase_index += 1
            return
        if phase_started is None:
            if name.startswith("recover_") and not window.encoder_card.reset_button.isEnabled():
                return
            phase_own, phase_world, phase_stats = reading, current, reading["sync"]
            accepted=action()
            if name.startswith('recover_') and accepted is not True:return
            phase_started = now
            return
        if now-phase_started < duration:
            return
        old = (phase_own["x"], phase_own["y"], math.radians(phase_own["heading_deg"]))
        new = (reading["x"], reading["y"], math.radians(reading["heading_deg"]))
        dx, dy, dh = relative_pose(new, old)
        if check in ("normal", "forward", "backward", "left", "right", "arc", "stop", "replay", "duplicates", "hold"):
            passed = reading["state"] == "active" and reading["errors"] == phase_own["errors"]
        else:
            passed = reading["state"] == "error" and math.hypot(dx,dy) < .0005
        if check == "forward":
            passed = passed and dx > .002
        if check == "backward":
            passed = passed and dx < -.002
        if check == "left":
            passed = passed and dh > .02 and math.hypot(dx,dy) < .001
        if check == "right":
            passed = passed and dh < -.02 and math.hypot(dx,dy) < .001
        if check == "arc":
            passed = passed and dx > .002 and dh > .02
        if check == "stop":
            passed = passed and current["v"] < .002 and abs(current["w"]) < .01
        if check == "hold":
            passed = passed and math.hypot(dx,dy) < .0005
        if check == "duplicates":
            passed = passed and reading["sync"]["ignored"] >= phase_stats["ignored"]+2
        if check == "overflow":
            passed = passed and reading["sync"]["overflows"] > phase_stats["overflows"]
        if check == "timeout":
            passed = passed and reading["sync"]["timeouts"] > phase_stats["timeouts"]
        if check == "epoch":
            passed = passed and reading["sync"]["epochs"] == phase_stats["epochs"]+1
        if check == "replay":
            replay_check()
            report["normal_phase_encoder_errors"] = reading["errors"]
            passed = passed and reading["errors"] == 0
        if name == "stationary_opencv_lidar":
            passed = passed and math.hypot(dx,dy) < .0005
            report["checks"]["opencv_both_cameras"] = all(d["mode"] == 3 and d["show_text"] for d in window.last_snapshot["images"].values())
        if name == "recover_epoch":
            report["checks"]["comparison_restored"] = reading["comparison"]["state"] == "active"
            report["checks"]["lidar_and_cameras_restored"] = window.last_snapshot["lidar"]["state"] == "live" and len(window.last_snapshot["images"]) == 2
        record = {"name": name, "passed": passed, "encoder": reading, "relative": [dx,dy,dh], "world": current}
        report["stages"].append(record)
        report["checks"][name] = passed
        print(name+": "+str(passed), flush=True)
        assert passed, "Failed stage: "+name
        if name == "clock_caught_up":
            window.scroll.ensureWidgetVisible(window.encoder_card)
            window.grab().save(str(directory / "panel_sync.png"))
        phase_index += 1
        phase_started = None
        if phase_index == len(phases):
            finish()
    except Exception:
        finish(traceback.format_exc())


signal.signal(signal.SIGINT, lambda *_: finish("Interrupted"))
signal.signal(signal.SIGTERM, lambda *_: finish("Terminated"))
timer = QTimer()
timer.timeout.connect(tick)
timer.start(30)
app.exec_()
sys.exit(0 if report.get("success") else 1)
