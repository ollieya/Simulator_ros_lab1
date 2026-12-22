"""Task 7: real ROS/Gazebo data and actual Qt controls; one zero-speed publisher.

Evidence QImages are held in a small fixed list and encoded after ROS/Qt stop,
so writing PNGs to /mnt/c cannot manufacture encoder delivery gaps.
"""
import collections
import copy
import json
import pathlib
import sys
import time
import traceback

import rosgraph
import rospy
from geometry_msgs.msg import Twist
from sensor_msgs.msg import CameraInfo
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication

from robot_panel.control import ControlConfig
from robot_panel.window import PanelWindow

root = pathlib.Path(__file__).resolve().parents[1]
from evidence_paths import evidence_dir
directory = evidence_dir(root,'perspective')
directory.mkdir(parents=True, exist_ok=True)
app = QApplication([sys.argv[0]])
app.setQuitOnLastWindowClosed(False)
window = PanelWindow(control_config=ControlConfig(linear_speed_m_s=0, angular_speed_rad_s=0))
window.resize(1360, 960)
window.show()
report = {"checks": {}, "phases": [], "test_speeds": [0, 0], "screenshots": []}
captures = []
commands = collections.deque(maxlen=2000)
ticks = []
events = []
window.bridge.event.connect(lambda text, level: events.append([text, level]))
started = time.monotonic()
phase_started = None
phase = -1
closing = False
closing_at = None
cmd_sub = None
info_sub = None
original_info = None
baseline = None


def check(name, passed):
    report["checks"][name] = bool(passed)
    assert passed, name


def shot(name, image):
    captures.append((name, image.copy()))


def perspective(front=False, line=False):
    window.image_controls.perspective_checks["front"].setChecked(front)
    window.image_controls.perspective_checks["line"].setChecked(line)


def mode(value, text=False):
    for selector in window.image_controls.camera_modes.values():
        selector.setCurrentIndex(value)
    window.image_controls.show_text.setChecked(text)


def applied(key):
    return window.last_snapshot["images"][key]["perspective"]["applied"]


def capture_pair():
    dialog = window.comparison_dialog
    pair = window.last_snapshot["comparisons"].get(dialog.camera)
    check("comparison_"+dialog.camera, dialog.isVisible() and pair and pair["after"] is not None and
          all(view.image is not None for view in dialog.views.values()))
    shot("comparison_"+dialog.camera+".png", dialog.grab().toImage())


def manual_safety():
    control = window.bridge.control
    check("control_ready", control.snapshot()["enabled"])
    window.motion_buttons["forward"].click()
    window.turn_buttons["left"].click()
    check("latched_states_under_load", control.snapshot()["motion"] == "forward" and control.snapshot()["turn"] == "left")
    window.turn_buttons["straight"].click()
    check("independent_stop_rotation", control.snapshot()["motion"] == "forward" and control.snapshot()["turn"] == "straight")
    window.estop_button.click()
    state = control.snapshot()
    check("emergency_stop", state["estop"] and state["linear"] == state["angular"] == 0)
    window.release_estop_button.click()
    window.mode_selector.setCurrentIndex(1)
    check("autonomous_blocks_manual", not control.snapshot()["enabled"] and
          not any(button.isEnabled() for button in window.control_buttons))
    window.mode_selector.setCurrentIndex(0)
    check("manual_returns_stopped", control.snapshot()["motion"] == "stop" and control.snapshot()["turn"] == "straight")


def suspend_front_info():
    global info_sub, original_info
    info_sub = next(s for s in window.bridge._subscribers if s.resolved_name == "/camera/camera_info")
    info_sub.unregister()
    with window.bridge._lock:
        original_info = window.bridge._camera_info["front"]
        bad = copy.deepcopy(original_info)
        bad.K = [0.]*9
        window.bridge._camera_info["front"] = bad


def missing_front_info():
    with window.bridge._lock:
        window.bridge._camera_info.pop("front", None)


def restore_info():
    global info_sub
    if info_sub is not None:
        window.bridge._subscribers.remove(info_sub)
        window.bridge._subscribers.append(rospy.Subscriber("/camera/camera_info", CameraInfo,
            window.bridge._receive_camera_info, callback_args="front", queue_size=1))
        with window.bridge._lock:
            window.bridge._camera_info["front"] = original_info
        info_sub = None


def enter(index):
    if index == 0:
        perspective(False, True)
    elif index == 1:
        perspective(True, False)
    elif index == 2:
        perspective(True, True)
    elif index == 3:
        window.image_controls.comparison_buttons["front"].click()
    elif index == 4:
        window.image_controls.comparison_buttons["line"].click()
    elif index == 5:
        window.comparison_dialog.close()
    elif 6 <= index <= 10:
        mode(index-6)
    elif index == 11:
        mode(3, True)
        window.lidar_group_selector.setCurrentIndex(1)
        window.image_controls.comparison_buttons["line"].click()
    elif index == 12:
        manual_safety()
        window.comparison_dialog.close()
        suspend_front_info()
    elif index == 13:
        missing_front_info()
    elif index == 14:
        restore_info()
        window.lidar_group_selector.setCurrentIndex(2)
    elif index == 15:
        window.image_controls.reset_button.click()


def validate(index):
    images = window.last_snapshot["images"]
    if index == 0:
        check("line_independent_enable", applied("line") and not applied("front"))
        check("line_widget_bev", window.camera_views["line"]._image.width() == 640)
    elif index == 1:
        check("front_independent_enable_line_disable", applied("front") and not applied("line"))
        check("front_widget_bev", window.camera_views["front"]._image.width() == 640)
    elif index == 2:
        check("both_perspectives", applied("front") and applied("line"))
        shot("panel_perspective.png", window.grab().toImage())
        for key in ("front", "line"):
            shot(key+"_panel_corrected.png", window.camera_views[key]._image)
    elif index in (3, 4):
        capture_pair()
        check("no_extra_subscribers_"+str(index), len(window.bridge._subscribers) == baseline["subscriptions"])
    elif index == 5:
        check("comparison_closed_releases_pair", not window.last_snapshot["comparisons"])
    elif 6 <= index <= 10:
        check("opencv_mode_"+str(index-6), all(data["mode"] == index-6 and data["perspective"]["applied"] for data in images.values()))
    elif index == 11:
        check("cameras_continue_under_load", all(window.last_snapshot["health"][key]["count"] > baseline["counts"][key]+10 for key in ("front", "line")))
        check("lidar_continues_under_load", window.last_snapshot["health"]["scan"]["count"] > baseline["counts"]["scan"]+10
              and window.lidar.reading["state"] == "live" and window.lidar.reading["displayed_count"] > 0)
        encoder = window.bridge.encoder_snapshot()
        check("encoder_active_under_load", encoder["state"] == "active" and encoder["errors"] == baseline["errors"]
              and encoder["sync"]["dropped"] == 0)
        check("ros_comparison_preserved", encoder["comparison"]["state"] == "active")
        report["load_encoder"] = encoder
    elif index in (12, 13):
        check("invalid_info_fallback" if index == 12 else "missing_info_fallback",
              not applied("front") and applied("line") and images["front"]["width"] == 320 and
              images["front"]["perspective"]["state"] == "no_calibration")
    elif index == 14:
        check("camera_info_recovery", applied("front") and applied("line"))
    elif index == 15:
        check("reset_restores_original_geometry", not applied("front") and not applied("line") and
              images["front"]["width"] == 320 and images["line"]["width"] == 640 and
              all(data["mode"] == 0 and not data["show_text"] for data in images.values()))


def stop():
    global closing, closing_at
    if closing:
        return
    restore_info()
    report["final_encoder"] = window.bridge.encoder_snapshot()
    report["warps"] = dict(window.bridge.camera_pipeline.warp_counts)
    report["renders"] = dict(window.bridge.camera_pipeline.render_counts)
    report["events"] = events
    closing, closing_at = True, time.monotonic()
    window.close()


def tick():
    global baseline, cmd_sub, phase, phase_started
    now = time.monotonic()
    ticks.append(now)
    try:
        if closing:
            if not window.bridge.isRunning():
                if cmd_sub is not None:
                    cmd_sub.unregister()
                timer.stop()
                app.quit()
            elif now-closing_at > 5:
                raise RuntimeError("ROS worker did not stop")
            return
        if now-started > 110:
            raise RuntimeError("Live test timed out")
        snapshot = window.last_snapshot
        if baseline is None:
            if not snapshot or not all(h["state"] == "live" and h["count"] >= 4 for h in snapshot["health"].values()):
                return
            if not window.bridge.control.snapshot()["enabled"] or window.bridge.encoder_snapshot()["state"] != "active":
                return
            check("initial_all_sensors", True)
            encoder = window.bridge.encoder_snapshot()
            baseline = {"counts": {key: h["count"] for key,h in snapshot["health"].items()},
                        "subscriptions": len(window.bridge._subscribers), "errors": encoder["errors"]}
            for key in ("front", "line"):
                shot(key+"_panel_original.png", window.camera_views[key]._image)
            pubs, _, _ = rosgraph.Master("/perspective_test_probe").getSystemState()
            publishers = next(nodes for topic,nodes in pubs if topic == "/cmd_vel")
            check("one_command_publisher", publishers == [rospy.get_name()])
            cmd_sub = rospy.Subscriber("/cmd_vel", Twist,
                lambda message: commands.append((time.monotonic(), message.linear.x, message.angular.z)), queue_size=100)
            phase, phase_started = 0, now
            enter(phase)
            return
        duration = 15 if phase == 11 else 1.6
        if now-phase_started < duration:
            return
        validate(phase)
        report["phases"].append({"index": phase, "duration": now-phase_started,
            "encoder": window.bridge.encoder_snapshot()["state"],
            "perspective": {key: value["perspective"] for key,value in snapshot["images"].items()}})
        phase += 1
        if phase > 15:
            stop()
        else:
            phase_started = now
            enter(phase)
    except Exception:
        report["error"] = traceback.format_exc()
        stop()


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
report["checks"]["all_commands_zero"] = len(commands) > 30 and all(v == w == 0 for _,v,w in commands)
report["checks"]["zero_on_close"] = bool(commands) and commands[-1][1:] == (0, 0)
report["command_count"] = len(commands)
report["command_max_gap_s"] = max((b[0]-a[0] for a,b in zip(commands, list(commands)[1:])), default=0)
report["success"] = not report.get("error") and all(report["checks"].values())
(directory/"live.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
print(json.dumps(report, indent=2, ensure_ascii=False))
sys.exit(0 if report["success"] else 1)
