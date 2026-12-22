"""Task 6 integration: two real ROS cameras, pixels, UI, safety and load; no motion."""
import copy
import gc
import json
import pathlib
import signal
import statistics
import sys
import threading
import time
import traceback
import tempfile

import cv2
import numpy as np
import rosgraph
import rospy
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QImage

from robot_panel.control import ControlConfig
from robot_panel.image_processing import process_rgb, display_rgb
from robot_panel.window import PanelWindow

root = pathlib.Path(__file__).resolve().parents[1]
from evidence_paths import evidence_dir
directory = evidence_dir(root,'images')
directory.mkdir(parents=True, exist_ok=True)
app = QApplication([sys.argv[0]])
app.setQuitOnLastWindowClosed(False)
evidence_temp = tempfile.TemporaryDirectory(prefix="ros_lab1_camera_evidence_")
evidence_exports = []
evidence_capture_ms = []
window = PanelWindow(control_config=ControlConfig(linear_speed_m_s=0, angular_speed_rad_s=0))
window.show()
report = {"checks": {}, "phases": [], "test_speeds": [0, 0],
          "method": "Real ROS Image streams, cv_bridge, actual UI settings and pixel comparisons; zero Twist only"}
started = time.monotonic()
phase_index = -1
phase_started = None
phase_before = None
closing_at = None
command_subscriber = None
detached_line = None
commands = []
command_lock = threading.Lock()
heartbeats = []
baseline_rss = None
last_stress_change = 0
stress_changes = 0


def rss_kib():
    for line in pathlib.Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])


def stage_evidence(image, destination):
    # Fast uncompressed capture on the Linux temporary filesystem. PNG compression
    # and Windows-mounted disk writes happen after the ROS/GUI test has stopped.
    began = time.monotonic()
    temporary = pathlib.Path(evidence_temp.name) / (str(len(evidence_exports))+".ppm")
    assert image.save(str(temporary), "PPM"), "Cannot stage screenshot"
    evidence_exports.append((temporary, destination))
    evidence_capture_ms.append((time.monotonic()-began)*1000)


def command(message):
    with command_lock:
        commands.append((time.monotonic(), message.linear.x, message.angular.z))


def configure(front=0, line=0, threshold=127, text=False):
    controls = window.image_controls
    controls.camera_modes["front"].setCurrentIndex(front)
    controls.camera_modes["line"].setCurrentIndex(line)
    controls.threshold_input.setValue(threshold)
    controls.show_text.setChecked(text)


def lose_line():
    global detached_line
    detached_line = next(s for s in window.bridge._subscribers if s.resolved_name == "/camera_line/image")
    detached_line.unregister()


def corrupt_line():
    with window.bridge._lock:
        bad = copy.deepcopy(window.bridge._raw["line"][1])
    bad.data = b"broken"
    bad.header.stamp = rospy.Time.now()
    window.bridge._receive(bad, "line")  # Local fault injection, never published to ROS.


def restore_line():
    global detached_line
    if detached_line is not None:
        window.bridge._subscribers.remove(detached_line)
        window.bridge._subscribers.append(rospy.Subscriber("/camera_line/image", Image,
            window.bridge._receive, callback_args="line", queue_size=1, buff_size=2**23))
        detached_line = None


def check_controls():
    controls = window.bridge.control
    assert controls.snapshot()["enabled"], "Manual control not ready"
    window.motion_buttons["forward"].click()
    window.turn_buttons["left"].click()
    assert (controls.snapshot()["motion"], controls.snapshot()["turn"]) == ("forward", "left")
    window.turn_buttons["straight"].click()
    assert controls.snapshot()["motion"] == "forward"
    window.motion_buttons["stop"].click()
    window.mode_selector.setCurrentIndex(1)
    assert not any(b.isEnabled() for b in window.control_buttons)
    window.mode_selector.setCurrentIndex(0)
    assert controls.command() == (0, 0)
    pump = window.bridge.command_pump
    count = pump.publish_count
    click_at = time.monotonic()
    window.estop_button.click()
    assert controls.snapshot()["estop"] and controls.command() == (0, 0)
    assert pump.publish_count > count
    report["emergency_call_duration_s"] = time.monotonic()-click_at
    report["emergency_zero_publish_at"] = pump.last_publish[0]
    assert not any(b.isEnabled() for b in window.control_buttons)
    window.release_estop_button.click()
    assert controls.command() == (0, 0) and not controls.snapshot()["estop"]
    # Since task 10, entering autonomous mode selects line/BEV analysis. Restore
    # this test's pure OpenCV input before its pixel-exact comparisons.
    window.lane_card.enable.setChecked(False)
    for check in window.image_controls.perspective_checks.values(): check.setChecked(False)
    report["checks"]["manual_modes_estop_under_load"] = True


phases = [
    ("original_baseline", lambda: configure(), 5.0, (0, 0, 127, False)),
    ("gray", lambda: configure(1, 1), 1.0, (1, 1, 127, False)),
    ("binary127", lambda: configure(2, 2), 1.0, (2, 2, 127, False)),
    ("binary_low", lambda: configure(2, 2, 40), 1.0, (2, 2, 40, False)),
    ("binary_high", lambda: configure(2, 2, 255), 1.0, (2, 2, 255, False)),
    ("canny", lambda: configure(3, 3), 1.0, (3, 3, 127, False)),
    ("blur", lambda: configure(4, 4), 1.0, (4, 4, 127, False)),
    ("independent", lambda: configure(0, 2), 1.0, (0, 2, 127, False)),
    ("text_on", lambda: configure(0, 2, text=True), 1.0, (0, 2, 127, True)),
    ("text_off", lambda: configure(0, 2, text=False), 1.0, (0, 2, 127, False)),
    ("reset", lambda: window.image_controls.reset_button.click(), 1.0, (0, 0, 127, False)),
    ("line_lost", lose_line, 3.7, None),
    ("line_corrupt", corrupt_line, .7, None),
    ("line_recovery", restore_line, 1.5, (0, 0, 127, False)),
    ("stress_switching", lambda: None, 7.0, None),
    ("heavy_canny", lambda: configure(3, 3, text=True), 5.0, (3, 3, 127, True)),
    ("heavy_blur", lambda: configure(4, 4, text=True), 5.0, (4, 4, 127, True)),
    ("controls_processing", check_controls, 1.0, (4, 4, 127, True)),
    ("final_reset", lambda: window.image_controls.reset_button.click(), .8, (0, 0, 127, False)),
]


def image_array(image):
    pointer = image.constBits()
    pointer.setsize(image.byteCount())
    rows = np.frombuffer(pointer, np.uint8).reshape(image.height(), image.bytesPerLine())
    return rows[:, :image.width()*3].reshape(image.height(), image.width(), 3).copy()


def paired_images(expected):
    snapshot = window.last_snapshot
    if snapshot is None:
        return None
    result = {}
    for camera, mode in (("front", expected[0]), ("line", expected[1])):
        data = snapshot["images"].get(camera)
        cache = window.bridge.camera_pipeline.cache.get(camera)
        if (data is None or cache is None or cache[0] != data["source_version"] or
                data["mode"] != mode or data["threshold"] != expected[2] or data["show_text"] != expected[3]
                or data['perspective']['requested'] or data.get('lane') is not None):
            return None
        raw = cache[1]  # Owned read-only array; this reference survives replacement by the worker.
        pixels = image_array(data["image"])
        reference = display_rgb(process_rgb(raw, mode, expected[2]))
        if expected[3]:
            valid = not np.array_equal(pixels, reference) and np.array_equal(pixels[-20:], reference[-20:])
        else:
            valid = np.array_equal(pixels, reference)
        if not valid:
            raise AssertionError("Pixel mismatch for "+camera)
        result[camera] = {key:data[key] for key in ("mode", "threshold", "show_text", "source_version", "stamp",
            "width", "height", "source_encoding", "processed_channels", "processing_ms", "diagnostic_text")}
        result[camera].update({"pixel_check": valid, "nonzero_pixels": int(np.count_nonzero(pixels[:, :, 0])),
                              "matches_source_rgb": bool(np.array_equal(pixels, raw))})
    return result


def phase_stats(since, now):
    with command_lock:
        samples = [m for m in commands if since <= m[0] <= now]
    intervals = [b[0]-a[0] for a,b in zip(samples, samples[1:])]
    return {"messages": len(samples), "rate_hz": 1/statistics.mean(intervals) if intervals else None,
            "max_gap_s": max(intervals, default=0), "nonzero_messages": sum(bool(abs(v)+abs(w)) for _,v,w in samples)}


def finish(error=None):
    global closing_at
    if closing_at is not None:
        return
    if error:
        report["error"] = error
    restore_line()
    window.bridge.emergency_stop()
    report["final_encoder"] = window.bridge.encoder_snapshot()
    initial_errors = report.get("encoder_before_initial_reference", {}).get("errors", 0)
    report["encoder_input_errors_during_test"] = report["final_encoder"]["errors"]-initial_errors
    report["clock_diagnostics"] = list(window.bridge.clock_diagnostics)
    report["encoder_timing_trace"] = list(window.bridge.encoder_timing_trace)
    report["opencv_threads"] = cv2.getNumThreads()
    report["opencv_version"] = cv2.__version__
    report["settings_reset"] = str(window.bridge.image_options())
    report["processing_ms"] = {key:{"mean": statistics.mean(values), "max": max(values)}
        for key,values in window.bridge.camera_pipeline.timings.items() if values}
    report["gui_max_tick_gap_s"] = max((b-a for a,b in zip(heartbeats, heartbeats[1:])), default=0)
    report["checks"]["gui_responsive"] = report["gui_max_tick_gap_s"] < 1.5
    closing_at = time.monotonic()
    window.close()


def finalize():
    report["checks"]["worker_stopped"] = not window.bridge.isRunning()
    report["checks"]["no_nonzero_commands"] = all(v == 0 and w == 0 for _,v,w in commands)
    for camera in ("front", "line"):
        low = report.get("frames", {}).get("binary_low", {}).get(camera, {})
        high = report.get("frames", {}).get("binary_high", {}).get(camera, {})
        report["checks"][camera+"_threshold_changes_pixels"] = low.get("nonzero_pixels", 0) > high.get("nonzero_pixels", 0)
    report["success"] = not report.get("error") and all(report["checks"].values())
    report["status"] = ("passed_with_encoder_warning" if report["success"] and
        report.get("final_encoder", {}).get("state") != "active" else "passed" if report["success"] else "failed")
    (directory / "live.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    timer.stop()
    app.quit()


def tick():
    global command_subscriber, phase_index, phase_started, phase_before, baseline_rss, last_stress_change, stress_changes
    try:
        now = time.monotonic()
        heartbeats.append(now)
        if closing_at is not None:
            if not window.bridge.isRunning():
                finalize()
            return
        if now-started > 140:
            raise AssertionError("Timeout waiting for image processing test")
        if command_subscriber is None and window.bridge.command_pump is not None:
            command_subscriber = rospy.Subscriber("/cmd_vel", Twist, command, queue_size=100)
        snapshot = window.last_snapshot
        if phase_index == -1:
            if (snapshot is None or not all(h["state"] == "live" for h in snapshot["health"].values()) or
                    not window.bridge.control.snapshot()["enabled"] or
                    not window.encoder_card.reset_button.isEnabled() or
                    not all(v.render_count > 3 for v in window.camera_views.values())):
                return
            pubs = rosgraph.Master("/image_verifier").getSystemState()[0]
            nodes = [nodes for topic,nodes in pubs if topic == "/cmd_vel"]
            assert len(nodes) == 1 and len(nodes[0]) == 1, "Another command publisher exists"
            report["encoder_before_initial_reference"] = window.bridge.encoder_snapshot()
            window.encoder_card.reset_button.click()
            report["initial_health"] = snapshot["health"]
            gc.collect()
            baseline_rss = rss_kib()
            phase_index = 0
        name, action, duration, expected = phases[phase_index]
        if phase_started is None:
            phase_started = now
            phase_before = {"front": window.camera_views["front"].render_count,
                            "line": window.camera_views["line"].render_count,
                            "encoder_errors": window.bridge.encoder_snapshot()["errors"]}
            action()
            return
        if name == "stress_switching" and now-last_stress_change > .18:
            configure(stress_changes % 5, (stress_changes+2) % 5, 40+stress_changes % 180, bool(stress_changes % 2))
            last_stress_change = now
            stress_changes += 1
        if now-phase_started < duration:
            return
        pair = paired_images(expected) if expected is not None else None
        if expected is not None and pair is None:
            return  # Pair a displayed image with its exact source frame before comparing pixels.
        passed = True
        if name in ("line_lost", "line_corrupt"):
            wanted = "stale" if name == "line_lost" else "error"
            passed = snapshot["camera_states"]["line"]["state"] == wanted and window.camera_views["line"]._image is None
            passed = passed and window.camera_views["front"].render_count > phase_before["front"]
            passed = passed and snapshot["camera_states"]["front"]["state"] == "live"
        if name == "stress_switching":
            gc.collect()
            final_rss = rss_kib()
            report["memory"] = {"baseline_rss_kib": baseline_rss, "after_switching_rss_kib": final_rss,
                                 "growth_kib": final_rss-baseline_rss, "switches": stress_changes}
            passed = (final_rss-baseline_rss < 48*1024 and len(window.bridge.camera_pipeline.cache) == 2
                      and len(window.bridge.camera_pipeline.images) == 2
                      and len(window.bridge.camera_pipeline.text._text) == 2)
        if name in ("original_baseline", "heavy_canny", "heavy_blur"):
            stats = phase_stats(phase_started, now)
            report.setdefault("command_performance", {})[name] = stats
            passed = passed and stats["rate_hz"] is not None and 8 <= stats["rate_hz"] <= 12 and stats["max_gap_s"] < .6
        if pair is not None:
            report.setdefault("frames", {})[name] = pair
        encoder = window.bridge.encoder_snapshot()
        report["phases"].append({"name": name, "passed": passed, "elapsed_s": now-phase_started,
            "encoder_state": encoder["state"], "encoder_errors_added": encoder["errors"]-phase_before["encoder_errors"],
            "encoder_reason": encoder["reason"], "rss_kib": rss_kib(),
            "camera_counts": {key:window.camera_views[key].render_count for key in ("front", "line")}})
        if name in ("original_baseline", "gray", "binary127", "canny", "blur", "independent", "text_on", "text_off", "line_lost", "line_corrupt"):
            window.scroll.verticalScrollBar().setValue(0)
            stage_evidence(window.grab().toImage(), directory / ("panel_"+name+".png"))
            for camera, data in snapshot["images"].items():
                stage_evidence(data["image"], directory / (name+"_"+camera+".png"))
        report["checks"][name] = passed
        print(name+": "+str(passed), flush=True)
        assert passed, "Failed phase: "+name
        if name == "final_reset":
            for key in ("scan", "odom", "joints"):
                report["checks"][key+"_continues"] = snapshot["health"][key]["count"] > report["initial_health"][key]["count"]+20
            report["checks"]["lidar_still_draws"] = snapshot["lidar"]["state"] == "live" and snapshot["lidar"]["displayed_count"] > 0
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
try:
    for temporary, destination in evidence_exports:
        assert QImage(str(temporary)).save(str(destination)), "Cannot export PNG"
    report["evidence_captures"] = len(evidence_exports)
    report["max_uncompressed_capture_ms"] = max(evidence_capture_ms, default=0)
except Exception:
    report["success"] = False
    report["status"] = "failed"
    report["evidence_error"] = traceback.format_exc()
finally:
    evidence_temp.cleanup()
(directory / "live.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
sys.exit(0 if report.get("success") else 1)
