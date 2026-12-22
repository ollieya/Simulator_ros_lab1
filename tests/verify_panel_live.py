"""Exercise a real Qt window and real ROS subscriptions; export its own rendered UI."""
import argparse
import json
import pathlib
import sys
import time
import traceback

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication
import rosgraph

from robot_panel.window import PanelWindow
from robot_panel.control import ControlConfig

parser = argparse.ArgumentParser()
parser.add_argument("--offline", action="store_true")
parser.add_argument('--output', type=pathlib.Path)
parser.add_argument('--objects', action='store_true')
parser.add_argument('--navigation', action='store_true')
args = parser.parse_args()
root = pathlib.Path(__file__).resolve().parent.parent
directory = root / "evidence/panel"
if args.output is not None:
    directory = args.output
directory.mkdir(parents=True, exist_ok=True)
app = QApplication([sys.argv[0]])
window = PanelWindow(control_config=ControlConfig(linear_speed_m_s=0, angular_speed_rad_s=0))
if args.objects:
    window.object_card.enable.setChecked(True)
if args.navigation:
    window.navigation_card.enable.setChecked(True)
    window.navigation_card.debug.setChecked(True)
window.show()
started = time.monotonic()
ready_at = None
heartbeats = []
report = {"mode": "offline" if args.offline else "live", "checks": {}, "layouts": []}
report["test_motion_speeds"] = [0, 0]
completed = False
pending_captures = []  # Finite layout list; encode PNG only after the ROS worker stops.


def layout_snapshot(width, height, filename):
    window.resize(width, height)
    window.scroll.verticalScrollBar().setValue(0)
    QTimer.singleShot(300, lambda: capture_layout(filename))


def capture_layout(filename):
    try:
        cards = {key: getattr(window, key) for key in
                 ("cameras", "image_controls", "navigation_card", "mission_card", "localization_card", "object_card", "lane_card", "telemetry", "encoder_card", "lidar_card", "controls", "events_card")}
        overlaps = []
        keys = list(cards)
        for index, a in enumerate(keys):
            for b in keys[index+1:]:
                a_rect = cards[a].rect().translated(cards[a].mapTo(window.body, cards[a].rect().topLeft()))
                b_rect = cards[b].rect().translated(cards[b].mapTo(window.body, cards[b].rect().topLeft()))
                if a_rect.intersects(b_rect):
                    overlaps.append([a,b])
        horizontal_fit = window.body.minimumSizeHint().width() <= window.scroll.viewport().width()
        labels_fit = all(widget.fontMetrics().horizontalAdvance(widget.text()) <= widget.width()
                         for widget in window.values.values())
        camera_content_fits = all(not view.geometry().intersects(window.camera_details[key].geometry())
            and view.geometry().bottom() < view.parentWidget().height() for key,view in window.camera_views.items())
        pending_captures.append((filename, window.grab().toImage()))
        saved = True
        if args.objects and len(report['layouts']) == 0:
            pending_captures.append(('full_content.png', window.body.grab().toImage()))
            pending_captures.append(('objects_card.png', window.object_card.grab().toImage()))
        report["layouts"].append({"window": [window.width(), window.height()],
            "content_min_width": window.body.minimumSizeHint().width(),
            "viewport_width": window.scroll.viewport().width(), "horizontal_fit": horizontal_fit,
            "value_labels_fit": labels_fit, "overlaps": overlaps, "screenshot_saved": saved})
        report["layouts"][-1]["camera_content_fits"] = camera_content_fits
        if len(report["layouts"]) == 1:
            layout_snapshot(1000, 780, "panel_offline_1000.png" if args.offline else "panel_1000.png")
        elif len(report["layouts"]) == 2:
            layout_snapshot(900, 680, "panel_offline_900.png" if args.offline else "panel_900.png")
        else:
            finish()
    except Exception:
        report["error"] = traceback.format_exc()
        finish()


def finish():
    global completed
    if completed:
        return
    completed = True
    try:
        snapshot = window.last_snapshot
        report["checks"]["lidar_exact_size_and_scale"] = (
            window.lidar.width() == 400 and window.lidar.height() == 400 and window.lidar.PIXELS_PER_METER == 50)
        report["checks"]["control_buttons_match_connection"] = all(
            b.isEnabled() == window.bridge.control.snapshot()["enabled"] for b in window.control_buttons)
        report["checks"]["initial_command_is_zero"] = window.bridge.control.command() == (0.0, 0.0)
        report["checks"]["gui_responsive"] = len(heartbeats) > 30 and max(
            (b-a for a,b in zip(heartbeats, heartbeats[1:])), default=0) < 1.5
        report["checks"]["layouts_fit"] = bool(report["layouts"]) and all(
            r["horizontal_fit"] and r["value_labels_fit"] and r["camera_content_fits"] and not r["overlaps"] for r in report["layouts"])
        report["gui_refresh_count"] = window.refresh_count
        report["gui_max_heartbeat_gap_s"] = max((b-a for a,b in zip(heartbeats, heartbeats[1:])), default=0)
        report["displayed_values"] = {key: widget.text() for key,widget in window.values.items()}
        report["event_log"] = window.events.toPlainText().splitlines()
        if snapshot:
            report["master"] = snapshot["master"]
            report["health"] = snapshot["health"]
            report["readings"] = snapshot["readings"]
            report["rendered_cameras"] = {key: {"frames": view.render_count, "stamp": view.rendered_stamp,
                "image_size": [view._image.width(), view._image.height()] if view._image else None}
                for key,view in window.camera_views.items()}
        if args.offline:
            report["checks"]["offline_state"] = snapshot is not None and not snapshot["master"] and all(
                h["state"] == "waiting" for h in snapshot["health"].values())
            report["checks"]["offline_lidar_empty"] = window.lidar.reading["state"] != "live" and not window.lidar.reading["points"]
        else:
            report["checks"]["all_five_topics_live"] = snapshot is not None and all(
                h["state"] == "live" and h["count"] >= 3 for h in snapshot["health"].values())
            report["checks"]["two_images_rendered"] = all(v.render_count >= 3 for v in window.camera_views.values())
            report["checks"]["real_wheel_values"] = all(v is not None for v in snapshot["readings"].get("wheels", {}).values()) and len(snapshot["readings"].get("wheels", {})) == 2
            encoder = window.bridge.encoder_snapshot()
            report["encoder"] = encoder
            report["checks"]["encoder_active_and_comparison_paired"] = (
                encoder["state"] == "active" and encoder["comparison"]["state"] == "active")
            lidar = window.lidar.reading
            report["lidar"] = lidar
            report["checks"]["real_lidar_points_in_base_link"] = (
                lidar["state"] == "live" and lidar["displayed_count"] > 0 and lidar["transform"] is not None)
            master = rosgraph.Master("/panel_verification")
            pubs, subs, services = master.getSystemState()
            node = snapshot["node"]
            report["node"] = node
            report["node_publications"] = [topic for topic,nodes in pubs if node in nodes]
            report["node_subscriptions"] = [topic for topic,nodes in subs if node in nodes]
            report["cmd_vel_publishers"] = [nodes for topic,nodes in pubs if topic == "/cmd_vel"]
            report["checks"]["manual_command_publisher"] = "/cmd_vel" in report["node_publications"]
        report["success"] = all(report["checks"].values()) and "error" not in report
    except Exception:
        report["error"] = traceback.format_exc()
        report["success"] = False
    path = directory / ("offline.json" if args.offline else "live.json")
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    timer.stop()
    window.close()


def tick():
    global ready_at
    heartbeats.append(time.monotonic())
    snapshot = window.last_snapshot
    ready = snapshot is not None and ((not snapshot["master"]) if args.offline else (
        all(h["state"] == "live" for h in snapshot["health"].values())
        and all(v.render_count >= 3 for v in window.camera_views.values())))
    if ready and ready_at is None:
        if not args.offline:
            if not window.encoder_card.reset_button.isEnabled():
                return
            report["encoder_before_initial_reference"] = window.bridge.encoder_snapshot()
            window.encoder_card.reset_button.click()
            if args.navigation:
                window.navigation_card.enable.setChecked(False)
                window.navigation_card.enable.setChecked(True)
        ready_at = time.monotonic()
    if ready_at is not None and time.monotonic()-ready_at > (3 if args.offline else 8):
        timer.stop()
        layout_snapshot(1360, 960, "panel_offline.png" if args.offline else "panel_1360.png")
    elif time.monotonic()-started > 55:
        report["error"] = "Timed out waiting for real sensor data"
        finish()


timer = QTimer()
timer.timeout.connect(tick)
timer.start(50)
app.exec_()
report['checks']['screenshots_saved'] = all(image.save(str(directory/name)) for name, image in pending_captures)
report["checks"]["worker_stopped_on_close"] = not window.bridge.isRunning()
try:
    # Regression: a late/repeated emergency click must not publish on an unregistered handle.
    window.estop_button.click()
    report["checks"]["repeated_estop_after_close_safe"] = True
except Exception:
    report["checks"]["repeated_estop_after_close_safe"] = False
    report["error"] = traceback.format_exc()
report["success"] = all(report["checks"].values()) and "error" not in report
(directory / ("offline.json" if args.offline else "live.json")).write_text(
    json.dumps(report, indent=2, ensure_ascii=False) + "\n")
sys.exit(0 if report.get("success") else 1)
