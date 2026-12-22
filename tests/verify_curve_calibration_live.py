"""Stationary timing comparison for the optional live PyQt observer."""
import json
import os
from pathlib import Path
import statistics
import sys
import time

from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication
import rospy
import rosgraph

from robot_panel.control import ControlConfig
from robot_panel.window import PanelWindow


OUT = Path(os.environ.get("ROS_LAB_CURVE_LIVE_OUT", Path(__file__).resolve().parents[1]/
                          "evidence/autorace_curve_calibration/live"))


def metrics(values):
    if not values:
        return None
    samples = sorted(values)
    return dict(n=len(values), median=statistics.median(values),
                p95=samples[int(.95*(len(samples)-1))], maximum=max(values))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    window = PanelWindow(control_config=ControlConfig(linear_speed_m_s=0., angular_speed_rad_s=0.))
    profile = bool(os.environ.get("ROS_LAB_CURVE_PROFILE"))
    if profile:
        window.navigation_card.enable.setChecked(True)
        window._navigation_options_changed(True, "line", "bev")
        window.object_card.enable.setChecked(True)
        window.localization_card.enable.setChecked(True)
    window.show()
    commands, gui, observations, sensors = [], [], [], []
    image_samples, resources, image_subs = [], [], []
    state = dict(start=time.monotonic(), ready=None, opened=None, stop=None, closing=False, sub=None,
                 last=None, error=None, fault_started=None, fault_missing=False, fault_recovered=False)
    read_snapshot = window.bridge.curve_observation_snapshot

    def observer_snapshot():
        snapshot = read_snapshot()
        if state["fault_started"] is not None and not state["fault_missing"]:
            snapshot["cameras"]["line"] = None
        return snapshot

    window.bridge.curve_observation_snapshot = observer_snapshot

    def command(msg):
        commands.append(dict(t=time.monotonic(), v=msg.linear.x, omega=msg.angular.z))

    def image_received(msg, name):
        stamp = msg.header.stamp.to_nsec()
        image_samples.append(dict(t=time.monotonic(), camera=name, stamp_ns=stamp,
                                  age_ms=(rospy.Time.now().to_nsec()-stamp)/1e6))

    def finish(error=None):
        if state["closing"]:
            return
        state.update(error=error, closing=True)
        window.close()

    def tick():
        now = time.monotonic()
        try:
            if state["closing"]:
                if not window.bridge.isRunning():
                    timer.stop()
                    app.quit()
                return
            if now-state["start"] > 65:
                finish("live observer test timeout")
                return
            snapshot = window.last_snapshot or {}
            health = snapshot.get("health", {})
            if state["ready"] is None:
                if not (snapshot.get("initialized") and all(health.get(k, {}).get("state") == "live"
                                                           for k in ("front", "line", "scan")) and
                        window.bridge.encoder_snapshot()["state"] == "active"):
                    return
                state["ready"] = now
                state["sub"] = rospy.Subscriber("/cmd_vel", Twist, command, queue_size=200)
                if profile:
                    image_subs.extend(rospy.Subscriber(topic, Image, image_received, name, queue_size=1)
                                      for name, topic in (("front", "/camera/image"), ("line", "/camera_line/image")))
                pubs = dict(rosgraph.Master(rospy.get_name()).getSystemState()[0]).get("/cmd_vel", [])
                state["publishers"] = pubs
                if pubs != [rospy.get_name()]:
                    finish("unexpected command publishers")
                    return
            phase = "fault_test" if state["fault_started"] else ("observer" if state["opened"] else "baseline")
            gui.append(dict(t=now, phase=phase))
            if profile and (not resources or now-resources[-1]["t"] >= .25):
                rss = int(Path("/proc/self/statm").read_text().split()[1])*os.sysconf("SC_PAGE_SIZE")/2**20
                resources.append(dict(t=now, phase=phase, cpu_s=time.process_time(), rss_mib=rss))
            wheel = window.bridge.encoder_snapshot()
            sensors.append(dict(t=now, phase=phase, health={key: health.get(key, {}) for key in ("front", "line", "scan")},
                                own_odom_state=wheel["state"], own_odom_age_s=wheel["age_s"]))
            if state["opened"] is None and now-state["ready"] >= 6:
                window.mission_card.curve_analysis.click()
                state["opened"] = now
            if state["opened"] is not None:
                live = window.curve_dialog.latest
                if live and live is not state["last"]:
                    state["last"] = live
                    front, line = live.get("front") or {}, live.get("line") or {}
                    fused = live.get("fusion", {})
                    observations.append(dict(t=now, phase=phase, state=fused.get("state"), reason=fused.get("reason"),
                                             front_ms=front.get("detector_ms"), fusion_ms=fused.get("fusion_ms"),
                                             worker_ms=live.get("duration_ms"),
                                             front_decision_age_ms=1000*(now-front["arrived"]) if "arrived" in front else None,
                                             line_decision_age_ms=1000*(now-line["arrived"]) if "arrived" in line else None,
                                             stamp_skew_ms=fused.get("stamp_skew_ms"),
                                             motion_authorized=fused.get("motion_authorized", False),
                                             stages=live.get("timings", {}),
                                             front_stamp_ns=front.get("stamp_ns"), line_stamp_ns=line.get("stamp_ns"),
                                             delivery_ms=1000*(now-live["ready"]) if "ready" in live else None,
                                             front_ready_ros_age_ms=(live["ready_clock_ns"]-front["stamp_ns"])/1e6 if "ready_clock_ns" in live and "stamp_ns" in front else None,
                                             front_display_ros_age_ms=(rospy.Time.now().to_nsec()-front["stamp_ns"])/1e6 if "stamp_ns" in front else None,
                                             front_ready_age_ms=1000*(live["ready"]-front["arrived"]) if "ready" in live and "arrived" in front else None))
                    if profile and fused.get("state") == "observed" and not (OUT/"curve_observer.png").exists():
                        window.curve_dialog.grab().save(str(OUT/"curve_observer.png"))
                if now-state["opened"] >= 9 and state["stop"] is None:
                    if not (OUT/"curve_observer.png").exists():
                        window.curve_dialog.grab().save(str(OUT/"curve_observer.png"))
                    requested = time.monotonic()
                    window.estop_button.click()
                    acknowledged = window.bridge.command_pump.last_publish
                    state["stop"] = dict(requested=requested, publish=acknowledged,
                                         immediate_zero=window.bridge.control.command() == (0, 0))
                if state["fault_started"] is not None:
                    if not state["fault_missing"]:
                        if live and not live["line"] and live["front"] and live["fusion"]["state"] == "unavailable":
                            state["fault_missing"] = True
                    elif live and live["line"] and live["front"] and live["fusion"]["state"] == "observed":
                        state["fault_recovered"] = True
                        finish()
                    if now-state["fault_started"] > 7:
                        finish("observer camera loss or recovery did not appear")
                elif state["stop"] is not None and now-state["stop"]["requested"] >= 1.2:
                    state["fault_started"] = now
        except Exception as error:
            finish(repr(error))

    timer = QTimer()
    timer.timeout.connect(tick)
    timer.start(30)
    app.exec_()
    if state["sub"] is not None:
        state["sub"].unregister()
    for sub in image_subs:
        sub.unregister()
    stop = state["stop"]
    if stop:
        stop["local_zero_publish_ms"] = (stop["publish"][0]-stop["requested"])*1000
        stop["next_zero_receive_ms"] = next(((r["t"]-stop["requested"])*1000 for r in commands
                                             if r["t"] >= stop["requested"] and (r["v"], r["omega"]) == (0, 0)), None)
    aggregate = {}
    for phase in ("baseline", "observer"):
        sample = [r["t"] for r in gui if r["phase"] == phase]
        command_times = [r["t"] for r in commands if sample and sample[0] <= r["t"] <= sample[-1]]
        aggregate[phase] = dict(
            gui_interval_ms=metrics([(b-a)*1000 for a, b in zip(sample, sample[1:])]),
            pump_received_interval_ms=metrics([(b-a)*1000 for a, b in zip(command_times, command_times[1:])]),
            own_odom_age_ms=metrics([r["own_odom_age_s"]*1000 for r in sensors
                                    if r["phase"] == phase and r["own_odom_age_s"] is not None]))
        if profile and sample:
            usage = [r for r in resources if r["phase"] == phase]
            aggregate[phase].update(
                panel_cpu_percent=metrics([100*(b["cpu_s"]-a["cpu_s"])/(b["t"]-a["t"]) for a,b in zip(usage, usage[1:])]),
                panel_rss_mib=metrics([r["rss_mib"] for r in usage]),
                sensor_rate_hz={k: metrics([r["health"][k]["rate_hz"] for r in sensors if r["phase"] == phase
                                            and r["health"][k].get("rate_hz") is not None]) for k in ("front", "line", "scan")},
                image_arrival_ros_age_ms={k: metrics([r["age_ms"] for r in image_samples if r["camera"] == k
                                                      and sample[0] <= r["t"] <= sample[-1]]) for k in ("front", "line")})
    summary = dict(success=state["error"] is None and bool(observations) and bool(stop) and
                   stop["immediate_zero"] and state["fault_recovered"] and all(r["v"] == r["omega"] == 0 for r in commands),
                   error=state["error"], command_publishers=state.get("publishers"), nonzero_commands=sum(
                       bool(r["v"] or r["omega"]) for r in commands),
                   timings=aggregate, stop=stop, observations=observations, commands=commands, health=sensors,
                   image_samples=image_samples, resources=resources, qt_curve_paint_ms=list(window.curve_dialog.plot.paint_ms),
                   observer_camera_loss=dict(injection="line camera withheld from observer snapshot",
                                             front_remains_visible=state["fault_missing"], recovery=state["fault_recovered"]))
    (OUT/"timing.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print({k: summary[k] for k in ("success", "error", "nonzero_commands", "timings", "stop")})
    raise SystemExit(0 if summary["success"] else 1)


if __name__ == "__main__":
    main()
