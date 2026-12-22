"""Actual Gazebo scan/TF/Qt tests. Optional short movements through the existing UI."""
import argparse
import json
import math
import pathlib
import signal
import statistics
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
from robot_panel.window import PanelWindow

parser = argparse.ArgumentParser()
parser.add_argument("--motion", action="store_true", help="Permit short safe motion tests")
args = parser.parse_args()
root = pathlib.Path(__file__).resolve().parents[1]
from evidence_paths import evidence_dir
directory = evidence_dir(root,'lidar')
directory.mkdir(parents=True, exist_ok=True)
app = QApplication([sys.argv[0]])
app.setQuitOnLastWindowClosed(False)
window = PanelWindow(control_config=ControlConfig(linear_speed_m_s=.02 if args.motion else 0,
                                                 angular_speed_rad_s=.12 if args.motion else 0))
window.show()
report = {"checks": {}, "stages": [], "samples": {}, "motion_requested": args.motion,
          "method": "Actual LaserScan, TF at scan timestamp, QPainter window and existing manual buttons"}
lock = threading.Lock()
world = None
clearance = None
min_clearance = float("inf")
subscribers = []
initial = None
before_motion = None
before_rotation = None
phase_index = -1
phase_started = None
started = time.monotonic()
closing_at = None
safe_motion = False
detached_scan = None
original_lookup = None
heartbeats = []


def pose(message):
    global world
    if "autorace" not in message.name:
        return
    i = message.name.index("autorace")
    p, q, v = message.pose[i].position, message.pose[i].orientation, message.twist[i]
    with lock:
        world = {"x": p.x, "y": p.y, "yaw": math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z)),
                 "v": math.hypot(v.linear.x, v.linear.y), "w": v.angular.z}


def scan(message):
    global clearance, min_clearance
    values = [v for v in message.ranges if math.isfinite(v) and message.range_min <= v <= message.range_max]
    if values:
        with lock:
            clearance = min(values)
            min_clearance = min(min_clearance, clearance)


def command(motion="stop", turn="straight"):
    for buttons, state in ((window.motion_buttons, motion), (window.turn_buttons, turn)):
        assert buttons[state].isEnabled(), "Control unexpectedly disabled"
        buttons[state].click()


def detach():
    global detached_scan
    detached_scan = next(sub for sub in window.bridge._subscribers if sub.resolved_name == "/scan")
    detached_scan.unregister()  # Real message interruption to the panel only; Gazebo stays running.


def restore():
    global detached_scan
    if detached_scan is not None:
        window.bridge._subscribers.remove(detached_scan)
        window.bridge._subscribers.append(rospy.Subscriber("/scan", LaserScan, window.bridge._receive,
            callback_args="scan", queue_size=1, buff_size=2**23))
        detached_scan = None


def lose_tf():
    global original_lookup
    original_lookup = window.bridge.lidar_tf.lookup
    window.bridge.lidar_tf.lookup = lambda data: (None, "Тест: TF временно недоступен")


def restore_tf():
    global original_lookup
    if original_lookup is not None:
        window.bridge.lidar_tf.lookup = original_lookup
        original_lookup = None


def prepare_motion():
    # Establish the encoder reference immediately before the controlled route.
    report["encoder_before_motion_reference"] = window.bridge.encoder_snapshot()
    assert window.encoder_card.reset_button.isEnabled(), "Robot must be still before setting encoder reference"
    window.encoder_card.reset_button.click()


def save_view(name):
    window.scroll.ensureWidgetVisible(window.lidar_card)
    # Capture before advancing the phase/selector; grab repaints dirty children.
    window.grab().save(str(directory / name))


phases = [
    ("stationary_all", lambda: None, 1.2),
    ("group5", lambda: window.lidar_group_selector.setCurrentIndex(1), 1.0),
    ("group10", lambda: window.lidar_group_selector.setCurrentIndex(2), 1.0),
    ("restore_all", lambda: window.lidar_group_selector.setCurrentIndex(0), .7),
    ("scan_interruption", detach, 1.8),
    ("scan_recovery", restore, 1.3),
    ("tf_unavailable", lose_tf, .7),
    ("tf_recovery", restore_tf, .8),
    ("prepare_motion_reference", prepare_motion, .6),
    ("forward", lambda: command("forward"), 1.5),
    ("stop_forward", command, 1.0),
    ("rotate_left", lambda: command("stop", "left"), 1.3),
    ("stop_rotation", command, 1.0),
    ("emergency_stop", lambda: window.estop_button.click(), .6),
]


def finish(error=None):
    global closing_at
    if closing_at is not None:
        return
    if error:
        report["error"] = error
    restore_tf()
    restore()
    window.bridge.emergency_stop()
    report["final_encoder"] = window.bridge.encoder_snapshot()
    report["clock_diagnostics"] = list(window.bridge.clock_diagnostics)
    with lock:
        report["final_world"] = dict(world) if world else None
        report["min_clearance_m"] = min_clearance if math.isfinite(min_clearance) else None
    report["gui_max_tick_gap_s"] = max((b-a for a,b in zip(heartbeats, heartbeats[1:])), default=0)
    report["checks"]["gui_responsive"] = report["gui_max_tick_gap_s"] < 1.5
    closing_at = time.monotonic()
    window.close()


def finalize():
    report["checks"]["worker_stopped"] = not window.bridge.isRunning()
    report["success"] = not report.get("error") and all(report["checks"].values())
    filename = "live_motion.json" if args.motion else "live_stationary.json"
    (directory / filename).write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k != "samples"}, indent=2, ensure_ascii=False), flush=True)
    timer.stop()
    app.quit()


def verify_projection(reading):
    return all(abs(p["screen_x"]-(200-p["y"]*50)) < 1e-9 and
               abs(p["screen_y"]-(200-p["x"]*50)) < 1e-9 and
               0 <= p["screen_x"] < 400 and 0 <= p["screen_y"] < 400 for p in reading["points"])


def rotation_alignment(before, after):
    a = {p["index"]: p["range"] for p in before["points"]}
    b = {p["index"]: p["range"] for p in after["points"]}
    n = before["total_count"]
    scores = []
    for shift in range(-9, 10):
        errors = [abs(value-a[(i+shift) % n]) for i,value in b.items() if (i+shift) % n in a]
        if len(errors) >= 20:
            scores.append((statistics.median(errors), shift, len(errors)))
    return min(scores) if scores else None


def tick():
    global subscribers, initial, phase_index, phase_started, safe_motion, before_motion, before_rotation
    try:
        now = time.monotonic()
        heartbeats.append(now)
        if closing_at is not None:
            if not window.bridge.isRunning():
                finalize()
            return
        if now-started > 85:
            raise AssertionError("Deadline waiting for real scan/TF/UI")
        if not subscribers and window.bridge.command_pump is not None:
            subscribers = [rospy.Subscriber("/gazebo/model_states", ModelStates, pose, queue_size=1),
                           rospy.Subscriber("/scan", LaserScan, scan, queue_size=1)]
        snapshot = window.last_snapshot
        reading = window.lidar.reading
        with lock:
            current = dict(world) if world else None
            distance = clearance
        if phase_index == -1:
            if (snapshot is None or reading["state"] != "live" or current is None or distance is None or
                not window.bridge.control.snapshot()["enabled"] or
                not all(v.render_count > 3 for v in window.camera_views.values()) or
                not window.encoder_card.reset_button.isEnabled()):
                return
            pubs = rosgraph.Master("/lidar_test").getSystemState()[0]
            nodes = [nodes for topic,nodes in pubs if topic == "/cmd_vel"]
            assert len(nodes) == 1 and len(nodes[0]) == 1, "More than one command publisher"
            initial = current
            report["initial_world"] = initial
            report["encoder_before_reference"] = window.bridge.encoder_snapshot()
            # Explicit test preparation, just as a user sets the initial reference at rest.
            window.encoder_card.reset_button.click()
            report["checks"]["initial_encoder_reference_set"] = window.bridge.encoder_snapshot()["state"] == "active"
            safe_motion = (args.motion and distance > .20 and current["v"] < .002 and abs(current["w"]) < .01
                           and .6 < current["x"] < 1.0 and abs(current["y"]+1.747) < .1 and abs(current["yaw"]) < .35)
            report["motion_safety"] = {"permitted": safe_motion, "clearance": distance,
                "reason": "Free starting straight, stopped robot, only one publisher" if safe_motion else
                          "Motion not requested or free starting straight/stationary conditions not satisfied"}
            phase_index = 0
        assert math.hypot(current["x"]-initial["x"], current["y"]-initial["y"]) < .045, "Travel envelope exceeded"
        assert abs(current["yaw"]-initial["yaw"]) < .25, "Turn envelope exceeded"
        assert distance > .16, "Safety clearance exceeded"
        name, action, duration = phases[phase_index]
        if name in ("forward", "stop_forward", "rotate_left", "stop_rotation") and not safe_motion:
            report["stages"].append({"name": name, "skipped": report["motion_safety"]["reason"]})
            phase_index += 1
            return
        if phase_started is None:
            if name == "forward":
                before_motion = {"scan": reading, "world": current}
            if name == "rotate_left":
                before_rotation = {"scan": reading, "world": current}
            phase_started = now
            action()
            return
        if now-phase_started < duration:
            return
        passed = True
        if name in ("scan_interruption", "tf_unavailable"):
            expected = "stale" if name == "scan_interruption" else "no_tf"
            passed = reading["state"] == expected and reading["displayed_count"] == 0 and window.lidar.drawn_count == 0
            save_view("panel_"+name+".png")
        else:
            passed = reading["state"] == "live" and reading["displayed_count"] > 0
            passed = passed and verify_projection(reading)
        if name == "stationary_all":
            report["checks"]["map_size_scale_center"] = (window.lidar.width() == 400 and window.lidar.height() == 400
                and window.lidar.PIXELS_PER_METER == 50 and verify_projection(reading))
            report["checks"]["actual_tf_used"] = reading["transform"] is not None and reading["target_frame"] == "base_link"
            report["checks"]["invalid_real_returns_filtered"] = reading["invalid_count"] > 0 and all(
                reading["metadata"]["range_min"] <= p["range"] <= reading["metadata"]["range_max"] for p in reading["points"])
            save_view("panel_lidar_all.png")
        if name in ("group5", "group10"):
            group = 5 if name == "group5" else 10
            passed = passed and reading["group_size"] == group and 0 < reading["selected_count"] <= reading["valid_count"]
            save_view("panel_lidar_"+name+".png")
        if name == "stop_forward":
            dx, dy = current["x"]-before_motion["world"]["x"], current["y"]-before_motion["world"]["y"]
            before = {p["index"]: p["range"] for p in before_motion["scan"]["points"]}
            differences = [abs(p["range"]-before[p["index"]]) for p in reading["points"] if p["index"] in before]
            change = statistics.median(differences)
            report["forward_response"] = {"world_dx": dx, "world_dy": dy, "median_range_change_m": change}
            passed = passed and dx > .003 and change > .0003 and current["v"] < .002
        if name == "stop_rotation":
            yaw = current["yaw"]-before_rotation["world"]["yaw"]
            alignment = rotation_alignment(before_rotation["scan"], reading)
            report["rotation_response"] = {"yaw_change_rad": yaw, "best_scan_alignment": alignment}
            passed = passed and yaw > .02 and alignment is not None and alignment[1] > 0 and abs(current["w"]) < .01
        if name == "emergency_stop":
            passed = passed and window.bridge.control.snapshot()["estop"] and window.bridge.control.command() == (0, 0)
            passed = passed and current["v"] < .002 and abs(current["w"]) < .01
            report["checks"]["cameras_preserved"] = all(v.render_count > 5 for v in window.camera_views.values())
            report["checks"]["own_odometry_preserved"] = window.bridge.encoder_snapshot()["state"] == "active"
        report["samples"][name] = reading
        report["checks"][name] = passed
        report["stages"].append({"name": name, "passed": passed, "state": reading["state"],
                                  "valid": reading["valid_count"], "displayed": reading["displayed_count"], "world": current,
                                  "encoder_state": window.bridge.encoder_snapshot()["state"]})
        print(name+": "+str(passed), flush=True)
        assert passed, "Failed stage: "+name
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
timer.start(50)
app.exec_()
sys.exit(0 if report.get("success") else 1)
