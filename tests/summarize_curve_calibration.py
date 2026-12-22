"""Evidence rollups and timing plots. No runtime controller configuration."""
from collections import Counter
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate_curve_calibration import Course, evaluate_points, reference_in_robot, save_csv, SURVEY
from robot_panel.lane_controller import LaneControllerConfig, desired_speeds
from robot_panel.lane_detection import LaneConfig, color_masks


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"evidence/autorace_curve_calibration"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def stats(values):
    return dict(minimum=float(np.min(values)), median=float(np.median(values)),
                p95=float(np.percentile(values, 95)), maximum=float(np.max(values)), n=len(values)) if values else None


def export_masks(directory, frames, config):
    masks = {"yellow": [], "white": []}
    contours = []
    for index, frame in enumerate(frames):
        rgb = cv2.cvtColor(cv2.imread(str(directory/f"front_{index:02d}.png")), cv2.COLOR_BGR2RGB)
        per_color = {}
        for color, mask in color_masks(rgb, config, np.ones(rgb.shape[:2], bool)).items():
            masks[color].append(mask)
            found = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            kept = [c for c in sorted(found, key=cv2.contourArea, reverse=True)[:16] if cv2.contourArea(c) >= 5]
            if [list(cv2.boundingRect(c)) for c in kept] != frame["contours"][color]:
                raise ValueError(f"Mask replay differs for {directory.name}/{index}/{color}")
            per_color[color] = [c.reshape(-1, 2).tolist() for c in kept]
        contours.append(per_color)
    np.savez_compressed(directory/"front_masks.npz", **masks)
    write(directory/"front_contours.json", contours)


def main():
    cv2.setNumThreads(1)
    cases = load(OUT/"detections.json")
    summary = load(OUT/"summary.json")
    prior = load(ROOT/"evidence/autorace_curve_visibility/clearance.json")
    lidar = load(OUT/"lidar_replay.json")
    with (OUT/"frames.csv").open(encoding="utf-8") as stream:
        frames = list(csv.DictReader(stream))
    by_case = []
    for station in cases:
        case = station["case"]
        selected = [row for row in frames if row["case"] == case["name"]]
        by_case.append(dict(case=case["name"], position=case["position"], lateral_mm=case["lateral_mm"],
                            yaw_deg=case["yaw_error_deg"], frames=len(selected),
                            paired=sum(row["front_state"] == "paired" for row in selected),
                            correct_pair=sum(row["identified"] == "True" for row in selected),
                            fused=sum(row["fusion_state"] == "observed" for row in selected),
                            max_error_mm=max((float(row["max_error_mm"]) for row in selected if row["max_error_mm"]), default=None),
                            minimum_nominal_clearance_mm=case["paint_preflight_m"]*1000,
                            front_fps=station["front_fps"], line_fps=station["line_fps"], lidar_hz=station["lidar_hz"]))
    with (OUT/"case_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=by_case[0])
        writer.writeheader()
        writer.writerows(by_case)

    course = Course(load(SURVEY))
    lane_config = LaneConfig.load()
    reference_points = []
    for station in cases:
        name = station["case"]["name"]
        directory = OUT/"stations"/name
        stripes = reference_in_robot(load(directory/"stationary.json"), course)
        for index, frame in enumerate(station["frames"]):
            rows, identified = evaluate_points(frame["front"], stripes, name, index)
            if identified != frame["identity"]:
                raise ValueError(f"Reference replay differs for {name}/{index}")
            reference_points.extend(rows)
        export_masks(directory, station["frames"], lane_config)
    save_csv(OUT/"reference_points.csv", reference_points)

    live_path = OUT/"live/timing.json"
    live = load(live_path)
    retest_path = OUT/"live/retest/timing.json"
    if retest_path.exists():
        retest = load(retest_path)
        if retest["success"]:
            live_path, live = retest_path, retest
    observations = [r for r in live["observations"] if r.get("phase", "observer") == "observer"]
    live_stats = {name: stats([o[name] for o in observations if o.get(name) is not None])
                  for name in ("front_ms", "fusion_ms", "worker_ms", "front_decision_age_ms", "line_decision_age_ms", "stamp_skew_ms")}
    lidar_ages = [r["signed_ros_age_ms"] for run in lidar["samples"] if "/stations/" in run["source"]
                 and "/autorace_curve_calibration/" in run["source"] for r in run["rows"]]
    imu = [s["imu"] for s in cases if s["imu"]["available"]]
    angle_effect = {}
    for station in cases:
        for row in station["tilt_sensitivity"]:
            key = (row["axis"], row["delta"])
            angle_effect[key] = max(angle_effect.get(key, 0.), row["p95_displacement_mm"])
    result = dict(
        static_geometric_margin_mm=prior["nominal"]["geometric_margin_m"]*1000,
        directly_measured=dict(front_stripe_error_mm=summary["errors"],
                               imu_normal_error_deg=stats([r["attitude_error_deg"] for r in imu]),
                               imu_skew_ms=stats([r["skew_ms"] for r in imu]), live_ms=live_stats,
                               lidar_signed_ros_age_ms=stats(lidar_ages),
                               fusion_camera_skew_ms=summary["timing"]["camera_skew_ms"]),
        model_sensitivity_mm=[dict(axis=axis, delta=delta, worst_station_p95_mm=error)
                              for (axis, delta), error in sorted(angle_effect.items())],
        model_delay_lease_brake_mm=prior["stress_terms_m"]["latency_lease_brake_m"]*1000,
        residual_after_existing_delay_model_only_mm=(prior["nominal"]["geometric_margin_m"]-
                                                       prior["stress_terms_m"]["latency_lease_brake_m"])*1000,
        unknown_dynamic=dict(attitude_and_height=True, wheel_slip_and_pose=True, closed_loop_tracking=True,
                             physical_stop_distance=True, dynamic_association=True),
        certified_total_uncertainty_mm=None, certified_residual_mm=None, permitted_unobserved_travel_m=0.,
        experimental_speed_and_leases_applied=False, motion_authorized=False, full_route_ready=False,
        stationary_front_admission=all(row["correct_pair"] >= 6 for row in by_case)
        and not summary["paired_wrong_or_unscored"],
        live_fusion_states=dict(Counter(r["state"] for r in observations)),
        live_source=str(live_path.relative_to(OUT)),
        phase_c_dynamic_calibration="not run; fusion/latency/obstacle prerequisites unconfirmed")
    write(OUT/"safety_budget.json", result)
    archive = load(ROOT/"evidence/navigation_stability/curve_first/report.json")
    config = LaneControllerConfig.load()
    delta = []
    for sample in archive["samples"]:
        nav = sample["navigation"]
        if nav["state"] != "FOLLOWING":
            continue
        _, omega, speed = desired_speeds(nav["lateral_error_m"], nav["heading_error_deg"], config.data)
        delta.append(max(abs(omega-nav["virtual_omega"]), abs(speed-nav["virtual_v"])))
    write(OUT/"r2_regression.json", dict(samples=len(delta), maximum_virtual_difference=max(delta),
                                        archived_motion=True, new_motion=False))

    if observations:
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
        start = live["commands"][0]["t"]
        for key, label in (("front_ms", "front"), ("fusion_ms", "fusion"), ("worker_ms", "whole job")):
            selected = [row for row in observations if row.get(key) is not None]
            axes[0, 0].plot([r["t"]-start for r in selected], [r[key] for r in selected], ".-", label=label)
        for key, label in (("front_decision_age_ms", "front"), ("line_decision_age_ms", "line")):
            selected = [row for row in observations if row.get(key) is not None]
            axes[0, 1].plot([r["t"]-start for r in selected], [r[key] for r in selected], ".-", label=label)
        axes[0, 1].axhline(100, ls="--", color="#b44e5c", label="research target")
        command = live["commands"]
        axes[1, 0].plot([r["t"]-start for r in command[1:]], [1000*(b["t"]-a["t"]) for a,b in zip(command, command[1:])])
        for key in ("v", "omega"):
            axes[1, 1].plot([r["t"]-start for r in command], [r[key] for r in command], label=key)
        if live.get("stop"):
            axes[1, 1].axvline(live["stop"]["requested"]-start, ls="--", color="#b44e5c", label="E-stop at rest")
        for axis, title in zip(axes.ravel(), ("Observer compute, ms", "Image age at observer display, ms",
                                             "Twist receive interval, ms", "Stationary Twist, SI")):
            axis.set(xlabel="Wall time, s", title=title)
            axis.grid(alpha=.25)
            if axis.get_legend_handles_labels()[0]:
                axis.legend(fontsize=8)
        fig.savefig(OUT/"timing.png", dpi=150)
        plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
