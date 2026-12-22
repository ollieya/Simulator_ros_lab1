"""Read-only reproduction with the actual panel, sensors and monotonic arrival trace."""
import json
import pathlib
import sys
import time

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication

from robot_panel.control import ControlConfig
from robot_panel.window import PanelWindow

root = pathlib.Path(__file__).resolve().parents[1]
output = root / "evidence/encoder_sync"
output.mkdir(parents=True, exist_ok=True)
app = QApplication([sys.argv[0]])
window = PanelWindow(control_config=ControlConfig(linear_speed_m_s=0, angular_speed_rad_s=0))
window.show()
started = time.monotonic()
last_capture = 0
ready = False
last_image = None
report = {"zero_speed_config": True, "screenshots": []}


def tick():
    global ready, last_capture, last_image
    now = time.monotonic()
    if window.last_snapshot and all(v.render_count > 3 for v in window.camera_views.values()):
        if not ready:
            window.image_controls.camera_modes["front"].setCurrentIndex(3)
            window.image_controls.camera_modes["line"].setCurrentIndex(3)
            window.image_controls.show_text.setChecked(True)
            ready = True
        if now-last_capture > .65:
            last_capture = now
            began = time.monotonic()
            last_image = window.grab().toImage()
            report["screenshots"].append({"start": began, "end": time.monotonic()})
    if now-started > 22:
        with window.bridge._estimator_lock:
            trace = list(window.bridge.encoder_timing_trace)
        report["trace"] = trace
        report["encoder"] = window.bridge.encoder_snapshot()
        report["ahead_events"] = list(window.bridge.clock_diagnostics)
        report["confirmed_after"] = []
        for fault in report["ahead_events"]:
            later = next((e for e in trace if e["kind"] == "clock" and
                e["arrival_wall"] >= fault["arrival_wall"] and e["stamp_ns"] >= fault["joint_ns"]), None)
            if later:
                report["confirmed_after"].append({"joint_ns": fault["joint_ns"],
                    "ahead_s": (fault["joint_ns"]-fault["callback_clock_ns"])*1e-9,
                    "confirmation_delay_s": later["arrival_wall"]-fault["arrival_wall"],
                    "confirmation_clock_ns": later["stamp_ns"]})
        (output / "timing_probe.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
        timer.stop()
        window.close()


timer = QTimer()
timer.timeout.connect(tick)
timer.start(100)
app.exec_()
if last_image is not None:
    last_image.save(str(output / "diagnostic_load.png"))
