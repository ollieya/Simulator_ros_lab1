"""Real ROS/Qt lane integration, bounded diagnostics, controlled ROI faults and optional tiny yaw.

ROI/fault injections are local to the test panel; they are never published to ROS.
Motion uses ONLY the existing manual buttons and command publisher. No teleporting.
"""
import argparse
import collections
import copy
import json
import math
import pathlib
import signal
import sys
import time
import traceback

import rosgraph
import rospy
from geometry_msgs.msg import Twist
from sensor_msgs.msg import CameraInfo, Image
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication

from robot_panel.control import ControlConfig
from robot_panel.lane_detection import LaneConfig, LaneDetector, DEFAULT_CONFIG
from robot_panel.window import PanelWindow

parser = argparse.ArgumentParser()
parser.add_argument("--motion", action="store_true")
args = parser.parse_args()
root = pathlib.Path(__file__).resolve().parents[1]
from evidence_paths import evidence_dir
directory = evidence_dir(root,'lanes')
directory.mkdir(parents=True, exist_ok=True)
app = QApplication([sys.argv[0]])
app.setQuitOnLastWindowClosed(False)
window = PanelWindow(control_config=ControlConfig(linear_speed_m_s=0, angular_speed_rad_s=.02 if args.motion else 0))
window.resize(1360, 960)
window.show()
report = {"checks": {}, "phases": [], "motion_allowed": args.motion,
          "test_speeds": [0, .02 if args.motion else 0], "screenshots": [],
          "negative_tests": "ROI restriction on real pixels, missing subscriptions and local corrupt-message/config injection; not natural occlusion on track"}
commands = collections.deque(maxlen=3000)
ticks = []
captures = []
events = []
window.bridge.event.connect(lambda text, level: events.append([text, level]))
started = time.monotonic()
phase_started = None
phase_index = -1
closing_at = None
baseline = None
cmd_sub = None
image_sub = None
info_sub = None
original_info = None
normal_detector = window.bridge.camera_pipeline.lane_detector
configuration = json.loads(DEFAULT_CONFIG.read_text())
left_data = copy.deepcopy(configuration)
left_data["profiles"]["line"]["bev"]["roi"] = [[.12, .1], [.45, .1], [.45, .95], [.12, .95]]
left_detector = LaneDetector(LaneConfig(left_data))
blank_data = copy.deepcopy(configuration)
blank_data["profiles"]["line"]["bev"]["roi"] = [[.45, .1], [.55, .1], [.55, .95], [.45, .95]]
blank_detector = LaneDetector(LaneConfig(blank_data))
invalid_detector = LaneDetector(path="/no/such/lanes-config.json")
motion_origin = None
rotation_started = None
rotation_stopped = None


def check(name, condition):
    report["checks"][name] = bool(condition)
    assert condition, name


def shot(name, image):
    captures.append((name, image.copy()))  # Fixed finite test list; encode PNG after shutdown.


def select(camera="line", source="bev"):
    card = window.lane_card
    card.camera.setCurrentIndex(card.camera.findData(camera))
    card.source.setCurrentIndex(card.source.findData(source))
    card.enable.setChecked(True)


def debug(mode):
    window.lane_card.debug_mode.setCurrentIndex(window.lane_card.debug_mode.findData(mode))
    window.lane_card.debug_button.click()


def modes(value, text=False):
    for selector in window.image_controls.camera_modes.values():
        selector.setCurrentIndex(value)
    window.image_controls.show_text.setChecked(text)


def lane():
    return window.last_snapshot["lane"]


def verify_detected(camera, source):
    result = lane()
    check(camera+"_"+source+"_detected", result["camera"] == camera and result["source"] == source and
          result["state"] == "detected" and result["left"]["state"] == result["right"]["state"] == "detected" and
          result["center"] is not None and result["metric_values"] is None)
    check(camera+"_"+source+"_consistent_coordinates", result["display_geometry_matches"] and result["overlay_on_main"])
    # Refresh the presentation from the SAME snapshot being asserted. The test
    # timer may run between a source-setting slot and the next GUI refresh.
    window._sync_lane(window.last_snapshot)
    check(camera+"_"+source+"_card", window.lane_card.last_result["state"] == "detected" and
          window.lane_card.values["center"].text() != "—")


def verify_debug(mode):
    data = window.last_snapshot.get("lane_debug")
    check("debug_"+mode, window.lane_dialog.isVisible() and data is not None and data["mode"] == mode
          and window.lane_dialog.view.image is not None and data["source_version"] == data["result"]["source_version"])
    shot("debug_"+mode+".png", window.lane_dialog.grab().toImage())
    if mode in ("yellow", "white"):
        shot("live_"+mode+"_mask.png", data["image"])


def replace_detector(detector):
    # Immutable detector/config reference swap for a local fault/ROI test.
    # No mutation of config files; a new real frame invalidates the previous cache.
    window.bridge.camera_pipeline.lane_detector = detector


def detach_camera():
    global image_sub
    image_sub = next(s for s in window.bridge._subscribers if s.resolved_name == "/camera_line/image")
    image_sub.unregister()


def corrupt_camera():
    detach_camera()
    with window.bridge._lock:
        bad = copy.deepcopy(window.bridge._raw["line"][1])
    bad.data = b"broken"
    window.bridge._receive(bad, "line")


def restore_camera():
    global image_sub
    if image_sub is not None:
        window.bridge._subscribers.remove(image_sub)
        window.bridge._subscribers.append(rospy.Subscriber("/camera_line/image", Image, window.bridge._receive,
            callback_args="line", queue_size=1, buff_size=2**23))
        image_sub = None


def corrupt_info():
    global info_sub, original_info
    info_sub = next(s for s in window.bridge._subscribers if s.resolved_name == "/camera_line/camera_info")
    info_sub.unregister()
    with window.bridge._lock:
        original_info = window.bridge._camera_info["line"]
        bad = copy.deepcopy(original_info)
        bad.K = [0.]*9
        window.bridge._camera_info["line"] = bad


def restore_info():
    global info_sub
    if info_sub is not None:
        window.bridge._subscribers.remove(info_sub)
        window.bridge._subscribers.append(rospy.Subscriber("/camera_line/camera_info", CameraInfo,
            window.bridge._receive_camera_info, callback_args="line", queue_size=1))
        with window.bridge._lock:
            window.bridge._camera_info["line"] = original_info
        info_sub = None


def manual_safety():
    check("manual_ready", window.bridge.control.snapshot()["enabled"])
    # State-only exercise: forward speed is hard-configured to zero.
    window.motion_buttons["forward"].click()
    check("forward_latches", window.bridge.control.snapshot()["motion"] == "forward")
    window.motion_buttons["stop"].click()
    window.motion_buttons["backward"].click()
    check("backward_latches", window.bridge.control.snapshot()["motion"] == "backward")
    window.estop_button.click()
    state = window.bridge.control.snapshot()
    check("emergency_stop", state["estop"] and state["linear"] == state["angular"] == 0)
    window.release_estop_button.click()
    window.mode_selector.setCurrentIndex(1)
    check("autonomous_block", not any(button.isEnabled() for button in window.control_buttons))
    window.mode_selector.setCurrentIndex(0)
    check("return_to_manual_stopped", window.bridge.control.snapshot()["motion"] == "stop")


def pose():
    reading = window.last_snapshot["readings"]["odom"]
    return reading["x"], reading["y"], math.radians(reading["heading_deg"])


def angle_difference(a, b):
    return math.atan2(math.sin(a-b), math.cos(a-b))


def ensure_single_publisher():
    publishers, _, _ = rosgraph.Master("/lane_test_safety").getSystemState()
    nodes = next(nodes for topic,nodes in publishers if topic == "/cmd_vel")
    check("one_cmd_vel_publisher", nodes == [rospy.get_name()])


def begin_rotation(direction):
    global motion_origin, rotation_started, rotation_stopped
    ensure_single_publisher()
    minimum = window.last_snapshot["lidar"]["minimum_m"]
    check("rotation_clearance", minimum is not None and minimum > .25)
    if motion_origin is None:
        motion_origin = pose()
        report["motion_origin"] = motion_origin
    rotation_started, rotation_stopped = time.monotonic(), None
    window.turn_buttons[direction].click()
    check("rotation_accepted_"+direction, window.bridge.control.snapshot()["turn"] == direction)


def update_rotation(direction):
    global rotation_stopped
    x, y, yaw = pose()
    delta = angle_difference(yaw, motion_origin[2])
    minimum = window.last_snapshot["lidar"]["minimum_m"]
    assert math.hypot(x-motion_origin[0], y-motion_origin[1]) < .02, "Unexpected translation"
    assert abs(delta) < .12 and minimum is not None and minimum > .20, "Rotation safety envelope"
    target_reached = delta >= .03 if direction == "left" else delta <= .005
    if rotation_stopped is None and target_reached:
        window.turn_buttons["straight"].click()
        rotation_stopped = time.monotonic()
    if rotation_stopped is None and time.monotonic()-rotation_started > 10:
        raise RuntimeError("Rotation target timeout")
    return rotation_stopped is not None and time.monotonic()-rotation_stopped > .8


def verify_rotated():
    verify_detected("line", "bev")
    report["rotated_pose"] = pose()
    report["rotated_lane"] = copy.deepcopy(lane())
    shot("rotated_bev_lines.png", window.camera_views["line"]._image)


def verify_load():
    snapshot = window.last_snapshot
    check("cameras_continue", all(snapshot["health"][key]["count"] > baseline["counts"][key]+15 for key in ("front", "line")))
    check("lidar_continues", snapshot["health"]["scan"]["count"] > baseline["counts"]["scan"]+15
          and window.lidar.reading["state"] == "live" and window.lidar.reading["displayed_count"] > 0)
    encoder = window.bridge.encoder_snapshot()
    check("encoder_no_false_sync_fault", encoder["state"] == "active" and encoder["errors"] == 0 and encoder["sync"]["dropped"] == 0)
    check("ros_comparison_preserved", encoder["comparison"]["state"] == "active")
    check("no_image_subscription_duplicates", len(window.bridge._subscribers) == baseline["subscriptions"])
    report["load_encoder"] = encoder
    verify_detected("line", "bev")


def verify_partial():
    check("partial_on_real_frame_restricted_roi", lane()["state"] == "partial" and
          lane()["left"]["state"] == "detected" and lane()["right"]["state"] == "missing" and lane()["center"] is None)
    check("partial_card_no_center", window.lane_card.values["center"].text() == "—")
    shot("restricted_roi_partial.png", window.lane_card.grab().toImage())


def verify_missing():
    check("absent_on_real_frame_restricted_roi", lane()["state"] == "missing" and lane()["center"] is None
          and lane()["left"]["state"] == lane()["right"]["state"] == "missing")


def verify_blocked():
    check("bad_calibration_clears_detection", lane()["state"] == "blocked" and lane()["center"] is None and
          window.last_snapshot["images"]["line"]["perspective"]["applied"] is False)


def verify_corrupt_camera():
    check("corrupt_camera_clears_detection", lane()["state"] == "error" and lane()["center"] is None)


def verify_lost_camera():
    check("missing_camera_clears_detection", lane()["state"] == "stale" and lane()["center"] is None and
          window.lane_card.values["center"].text() == "—" and window.lane_dialog.view.image is None)


def verify_off():
    check("disabled_clears_results", lane()["state"] == "off" and not window.bridge.camera_pipeline.lane_cache
          and not window.bridge.camera_pipeline.lane_debug_images)
    check("disabled_no_new_detection_work", dict(window.bridge.camera_pipeline.detection_counts) == report["disabled_counts"])


phases = []


def add(name, enter, verify, seconds=1.8):
    phases.append((name, enter, verify, seconds))


add("line_original", lambda: select("line", "original"), lambda: (verify_detected("line", "original"),
    shot("live_original_lines.png", window.camera_views["line"]._image)))
add("line_bev", lambda: window.image_controls.perspective_checks["line"].setChecked(True), lambda: (
    verify_detected("line", "bev"), check("bev_width_plausible", 170 < lane()["width_px"] < 230),
    shot("live_bev_lines.png", window.camera_views["line"]._image),
    shot("panel_lanes.png", window.grab().toImage()), shot("lane_card.png", window.lane_card.grab().toImage())))
add("overlay_off", lambda: window.lane_card.overlay.setChecked(False), lambda: check("overlay_off_analysis_on", lane()["state"] == "detected" and not lane()["overlay_on_main"]))
add("text_on_overlay_off", lambda: window.image_controls.show_text.setChecked(True), lambda: check("text_independent_of_overlay",
    window.last_snapshot["images"]["line"]["show_text"] and not lane()["overlay_on_main"] and lane()["state"] == "detected"))
for debug_mode in ("original", "yellow", "white", "roi", "result"):
    add("debug_"+debug_mode, lambda value=debug_mode: (window.lane_card.overlay.setChecked(True), modes(0), debug(value)),
        lambda value=debug_mode: verify_debug(value))
add("front_original", lambda: select("front", "original"), lambda: verify_detected("front", "original"))
add("front_bev", lambda: select("front", "bev"), lambda: verify_detected("front", "bev"))
for mode in range(5):
    add("opencv_"+str(mode), lambda value=mode: (select("line", "bev"), modes(value)),
        lambda value=mode: (verify_detected("line", "bev"), check("opencv_mode_"+str(value),
            all(data["mode"] == value for data in window.last_snapshot["images"].values()))))
add("partial_roi", lambda: replace_detector(left_detector), verify_partial)
add("missing_roi", lambda: replace_detector(blank_detector), verify_missing)
add("normal_roi_restored", lambda: replace_detector(normal_detector), lambda: verify_detected("line", "bev"))
add("invalid_config", lambda: replace_detector(invalid_detector), lambda: check("bad_config_nonfatal", lane()["state"] == "blocked" and bool(window.last_snapshot["images"])))
add("config_restored", lambda: replace_detector(normal_detector), lambda: verify_detected("line", "bev"))
add("corrupt_camera", corrupt_camera, verify_corrupt_camera, 1.0)
add("camera_recovered", restore_camera, lambda: verify_detected("line", "bev"))
add("camera_lost", detach_camera, verify_lost_camera, 2.2)
add("camera_returned", restore_camera, lambda: verify_detected("line", "bev"))
add("invalid_info", corrupt_info, verify_blocked)
add("info_restored", restore_info, lambda: verify_detected("line", "bev"))
if args.motion:
    add("rotate_left", lambda: begin_rotation("left"), lambda: check("small_left_rotation", angle_difference(pose()[2], motion_origin[2]) >= .025), 0)
    add("rotated_observation", lambda: None, verify_rotated)
    add("rotate_right", lambda: begin_rotation("right"), lambda: check("return_rotation", abs(angle_difference(pose()[2], motion_origin[2])) < .02), 0)
add("load", lambda: (modes(3, True), debug("result"), window.lidar_group_selector.setCurrentIndex(2)), verify_load, 15)
add("manual_safety", manual_safety, lambda: check("manual_safety_still_stopped", window.bridge.control.snapshot()["linear"] == window.bridge.control.snapshot()["angular"] == 0))


def disable():
    window.lane_card.enable.setChecked(False)
    report["disabled_counts"] = None


add("disabled", disable, verify_off, 2)


def stop(reason=None):
    global closing_at
    if closing_at is not None:
        return
    if reason:
        report["error"] = reason
    window.bridge.emergency_stop()
    restore_camera()
    restore_info()
    replace_detector(normal_detector)
    report["final_encoder"] = window.bridge.encoder_snapshot()
    report["detections"] = dict(window.bridge.camera_pipeline.detection_counts)
    report["events"] = events
    report["final_pose"] = pose() if baseline else None
    closing_at = time.monotonic()
    window.close()


def tick():
    global baseline, phase_index, phase_started, cmd_sub
    now = time.monotonic()
    ticks.append(now)
    try:
        if closing_at is not None:
            if not window.bridge.isRunning():
                if cmd_sub is not None:
                    cmd_sub.unregister()
                timer.stop()
                app.quit()
            elif now-closing_at > 5:
                raise RuntimeError("Worker shutdown timeout")
            return
        if now-started > 145:
            raise RuntimeError("Lane test timeout")
        snapshot = window.last_snapshot
        if baseline is None:
            if not snapshot or not all(h["state"] == "live" and h["count"] >= 4 for h in snapshot["health"].values()):
                return
            if window.bridge.encoder_snapshot()["state"] != "active" or not window.bridge.control.snapshot()["enabled"]:
                return
            check("initial_live_sensors", True)
            check("initial_detector_idle", not window.bridge.camera_pipeline.detection_counts)
            baseline = {"counts": {key: h["count"] for key,h in snapshot["health"].items()},
                        "subscriptions": len(window.bridge._subscribers)}
            ensure_single_publisher()
            cmd_sub = rospy.Subscriber("/cmd_vel", Twist,
                lambda msg: commands.append((time.monotonic(), msg.linear.x, msg.angular.z)), queue_size=100)
            phase_index, phase_started = 0, now
            phases[phase_index][1]()
            return
        name, enter, verify, duration = phases[phase_index]
        if name=='disabled' and report['disabled_counts'] is None:
            # A frame already running may finish after the GUI click. Start the
            # unchanged two-second no-work assertion after worker acknowledgement.
            if snapshot['image_settings'].lane_enabled:return
            report['disabled_counts']=dict(window.bridge.camera_pipeline.detection_counts)
            report['disable_worker_ack_wall']=now
            phase_started=now
            return
        if name in ("rotate_left", "rotate_right"):
            if not update_rotation("left" if name == "rotate_left" else "right"):
                return
        elif now-phase_started < duration:
            return
        # A live camera may briefly be stale under software rendering. Await an
        # actually fresh positive observation; keep the production 1.5 s limit.
        positive = (name.startswith(("line_", "front_", "opencv_")) or name in (
            "normal_roi_restored", "config_restored", "camera_recovered", "camera_returned", "info_restored", "rotated_observation", "load"))
        observation = snapshot["lane"]
        if positive and (observation.get("arrived") is None or now-observation["arrived"] > .8):
            if now-phase_started < duration+5:
                return
        verify()
        report["phases"].append({"name": name, "seconds": now-phase_started, "lane": copy.deepcopy(lane()),
                                  "encoder_state": window.bridge.encoder_snapshot()["state"]})
        phase_index += 1
        if phase_index >= len(phases):
            stop()
        else:
            phase_started = now
            phases[phase_index][1]()
    except Exception:
        report["error_observation"] = copy.deepcopy(window.last_snapshot.get("lane")) if window.last_snapshot else None
        report["error_card"] = copy.deepcopy(window.lane_card.last_result)
        report["error_selections"] = [window.lane_card.enable.isChecked(), window.lane_card.camera.currentData(), window.lane_card.source.currentData()]
        stop(traceback.format_exc())


signal.signal(signal.SIGINT, lambda *_: stop("Interrupted"))
signal.signal(signal.SIGTERM, lambda *_: stop("Terminated"))
timer = QTimer()
timer.timeout.connect(tick)
timer.start(50)
app.exec_()
for name, image in captures:
    assert image.save(str(directory/name)), name
    report["screenshots"].append(name)
report["gui_max_tick_gap_s"] = max((b-a for a,b in zip(ticks, ticks[1:])), default=0)
report["checks"]["gui_responsive"] = report["gui_max_tick_gap_s"] < .75
report["checks"]["worker_stopped_on_close"] = not window.bridge.isRunning()
report["checks"]["commands_safe"] = len(commands) > 50 and all(v == 0 and abs(w) <= (.0200001 if args.motion else 0) for _,v,w in commands)
report["checks"]["zero_on_close"] = bool(commands) and commands[-1][1:] == (0, 0)
report["command_count"] = len(commands)
report["nonzero_angular_commands"] = sum(w != 0 for _,v,w in commands)
report["checks"]["encoder_no_faults_entire_test"] = report["final_encoder"]["errors"] == 0 and report["final_encoder"]["sync"]["dropped"] == 0
report["success"] = not report.get("error") and all(report["checks"].values())
filename = "live_motion.json" if args.motion else "live.json"
(directory/filename).write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
print(json.dumps(report, indent=2, ensure_ascii=False))
sys.exit(0 if report["success"] else 1)
