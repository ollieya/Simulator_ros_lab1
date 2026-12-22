"""Independent evaluator for a frozen, image-only front lane detector."""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from curve_camera_evidence import Course, quaternion_matrix
from robot_panel.curve_sensor_fusion import CurveFusion, lower_observation
from robot_panel.front_lane_detection import FrontGroundProjection, detect_front_lane, FAR, PPM, REFERENCE
from robot_panel.lane_detection import LaneConfig
from robot_panel.perspective_correction import PerspectiveCalibrations


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"evidence/autorace_curve_calibration"
SURVEY = ROOT/"evidence/autorace_curve/course_geometry.json"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def camera_info(data):
    return SimpleNamespace(width=data["size"][0], height=data["size"][1],
                           K=data["K"], D=data["D"], P=data["P"], R=data["R"],
                           distortion_model=data["distortion_model"], header=SimpleNamespace(frame_id=data["frame"]))


def signed_distance(points, stripe):
    a = stripe[:-1]
    d = np.diff(stripe, axis=0)
    difference = points[:, None]-a
    along = np.clip(np.sum(difference*d, axis=2)/np.sum(d*d, axis=1), 0., 1.)
    residual = difference-along[..., None]*d
    lengths = np.linalg.norm(residual, axis=-1)
    best = lengths.argmin(axis=1)
    index = np.arange(len(points))
    side = d[best, 0]*residual[index, best, 1]-d[best, 1]*residual[index, best, 0]
    reference = a[best]+along[index, best, None]*d[best]
    return np.copysign(lengths[index, best], side), best, reference


def reference_in_robot(data, course):
    pose = data["independent_trajectory"][-1]
    rotation = quaternion_matrix(pose["quaternion"])
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    c, s = math.cos(yaw), math.sin(yaw)
    progress = np.linspace(-.30, course.length+.43, 620)
    return (course.points(progress)-[pose["x"], pose["y"]]) @ [[c, -s], [s, c]]


def evaluate_points(result, stripes, case, frame):
    rows = []
    for side, stripe in zip(("left", "right"), np.moveaxis(stripes, 1, 0)):
        points = np.asarray(result.get(side+"_m", []))
        if not len(points):
            continue
        error, segment, reference = signed_distance(points, stripe)
        for (x, y), e, nearest, (rx, ry) in zip(points, error, segment, reference):
            scored = 0 < nearest < len(stripe)-2 and .04 <= x <= .37
            rows.append(dict(case=case, frame=frame, side=side, x_m=float(x), y_m=float(y),
                             range_m=math.hypot(x, y), azimuth_deg=math.degrees(math.atan2(y, x)),
                             error_mm=float(e)*1000 if scored else None, scored=bool(scored),
                             reference_x_m=float(rx) if scored else None, reference_y_m=float(ry) if scored else None,
                             reference_range_m=math.hypot(rx, ry) if scored else None,
                             observation_state=result["state"]))
    relevant = [r for r in rows if r["scored"]]
    counts = Counter(r["side"] for r in relevant)
    identified = all(counts[side] >= 3 for side in ("left", "right")) and all(
        abs(r["error_mm"]) <= 40 for r in relevant)
    return rows, identified


def draw(directory, rgb, frame):
    ground = frame.ground_rgb.copy()
    result = frame.result
    for key, color in (("left_m", (255, 215, 75)), ("right_m", (100, 197, 255)), ("center_m", (88, 250, 167))):
        if result.get(key):
            points = np.asarray(result[key])
            pixels = np.rint(np.column_stack((REFERENCE-PPM*points[:, 1], PPM*(FAR-points[:, 0])))).astype(np.int32)
            cv2.polylines(ground, [pixels], False, color, 2, cv2.LINE_AA)
    raw = rgb.copy()
    for key, boxes in frame.contours.items():
        color = (230, 163, 51) if key == "yellow" else (93, 179, 255)
        for x, y, w, h in boxes:
            cv2.rectangle(raw, (x, y), (x+w-1, y+h-1), color, 1)
    masks = np.stack((frame.raw_masks["yellow"], frame.raw_masks["yellow"]//2+frame.raw_masks["white"]//2,
                      frame.raw_masks["white"]), axis=-1)
    height = max(ground.shape[0], raw.shape[0])
    panes = [cv2.copyMakeBorder(a, 25, height-a.shape[0], 0, 0, cv2.BORDER_CONSTANT) for a in (raw, masks, ground)]
    for pane, title in zip(panes, ("Raw RGB / candidate boxes", "Raw paint masks", "Ground / observed sections")):
        cv2.putText(pane, title, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, .43, (236, 236, 236), 1, cv2.LINE_AA)
    cv2.imwrite(str(directory/"detection.png"), cv2.cvtColor(np.hstack(panes), cv2.COLOR_RGB2BGR))


def imu_check(data, front_row):
    imu = [r for r in data.get("imu", []) if r["stamp_ns"] > 0 and r["frame"] == "base_footprint"]
    if not imu:
        return {"available": False, "reason": "no timestamped IMU attitude in base_footprint"}
    sample = min(imu, key=lambda row: abs(row["stamp_ns"]-front_row["stamp_ns"]))
    pose = data["independent_trajectory"][-1]
    measurement = quaternion_matrix(sample["quaternion"])[2, :]
    reference = quaternion_matrix(pose["quaternion"])[2, :]
    return dict(available=True, skew_ms=abs(sample["stamp_ns"]-front_row["stamp_ns"])/1e6,
                attitude_error_deg=math.degrees(math.acos(np.clip(measurement@reference, -1, 1))),
                measurement_normal=measurement.tolist(), reference_normal=reference.tolist(),
                orientation_covariance=sample["orientation_covariance"])


def sensitivity(projection, result):
    points = np.asarray(result.get("left_m", [])+result.get("right_m", []))
    if not len(points):
        return []
    uv, inside = projection.ground_to_pixels(points)
    rows = []
    for axis in ("pitch", "roll", "height"):
        values = (-.003, .003) if axis == "height" else (-2., -1., -.5, .5, 1., 2.)
        for value in values:
            angle = math.radians(value) if axis != "height" else 0.
            normal = (math.sin(angle), 0., math.cos(angle)) if axis == "pitch" else (
                0., math.sin(angle), math.cos(angle))
            altered, valid = projection.pixels_to_ground(uv, normal, value if axis == "height" else 0.)
            difference = np.linalg.norm(altered[:, :2]-points, axis=1)[valid & inside]
            if len(difference):
                rows.append(dict(axis=axis, delta=value, max_displacement_mm=float(difference.max())*1000,
                                 p95_displacement_mm=float(np.percentile(difference, 95))*1000,
                                 retained_points=int(len(difference)), total_points=len(points)))
    return rows


def stats(values):
    return dict(count=len(values), median=float(np.median(values)), p95=float(np.percentile(values, 95)),
                maximum=float(np.max(values))) if values else None


def main():
    cv2.setNumThreads(1)
    config = LaneConfig.load()
    calibrations = PerspectiveCalibrations()
    front_cal, line_cal = calibrations.get("front"), calibrations.get("line")
    course = Course(load(SURVEY))
    frames, points, case_data, timings = [], [], [], []
    cases = load(OUT/"cases.json")
    for epoch, case in enumerate(cases, 1):
        if not case["eligible"]:
            continue
        directory = OUT/"stations"/case["name"]
        raw = load(directory/"stationary.json")
        projection = FrontGroundProjection(camera_info(raw["camera_info"]["front"]), raw["camera_tf"]["front"], front_cal)
        stripes = reference_in_robot(raw, course)
        wheel = raw["own_odometry"]["odometry"]
        encoder = dict(wheel, epoch=epoch, history_revision=wheel["revision"])
        history = raw["own_odometry"]["poses"]
        fusion = CurveFusion()
        front_rows = raw["cameras"]["front"]["samples"]
        line_rows = raw["cameras"]["line"]["samples"]
        results = []
        for index, row in enumerate(front_rows):
            rgb = cv2.cvtColor(cv2.imread(str(directory/f"front_{index:02}.png")), cv2.COLOR_BGR2RGB)
            stamp, arrival = row["stamp_ns"], row["arrived"]
            # The replay releases a sample only after the saved wheel clock
            # confirmed both exposures. Raw arrival ROS skew is retained below.
            lower = min(line_rows, key=lambda s: abs(s["stamp_ns"]-stamp))
            clock = max(stamp, lower["stamp_ns"], row["clock_ns"], lower["clock_ns"])
            began = time.perf_counter()
            frame = detect_front_lane(rgb, projection, stamp_ns=stamp, arrived=arrival, clock_ns=clock,
                                      now=max(arrival, lower["arrived"]), epoch=epoch, lane_config=config)
            result = frame.result
            legacy = lower_observation(lower["legacy_lane"], ppm=line_cal.ppm, far=line_cal.far_m,
                                       reference_x=line_cal.reference_x, stamp_ns=lower["stamp_ns"],
                                       arrived=lower["arrived"], epoch=epoch, tf_ok=True)
            fused = fusion.update(result, legacy, encoder, history, now=max(arrival, lower["arrived"]),
                                  clock_ns=clock, epoch=epoch, prefer_lower=case["position"] == "exit")
            evaluated, identified = evaluate_points(result, stripes, case["name"], index)
            points.extend(evaluated)
            errors = [abs(r["error_mm"]) for r in evaluated if r["scored"]]
            timings.append(dict(detector_ms=result.get("detector_ms"), fusion_ms=fused["fusion_ms"],
                                replay_compute_ms=(time.perf_counter()-began)*1000,
                                raw_front_ros_age_ms=row["ros_age_s"]*1000,
                                raw_line_ros_age_ms=lower["ros_age_s"]*1000,
                                camera_skew_ms=abs(stamp-lower["stamp_ns"])/1e6))
            frames.append(dict(case=case["name"], position=case["position"], lateral_mm=case["lateral_mm"],
                               yaw_error_deg=case["yaw_error_deg"], frame=index, front_state=result["state"],
                               identified=bool(identified), front_reason=result["reason"], line_state=legacy["state"],
                               fusion_state=fused["state"], fusion_reason=fused["reason"],
                               max_error_mm=max(errors, default=None), p95_error_mm=stats(errors)["p95"] if errors else None,
                               observed_length_m=result.get("observed_length_m"), curvature_m_inv=result.get("curvature_m_inv"),
                               **timings[-1]))
            results.append(dict(front=result, fusion=fused, contours=frame.contours, identity=bool(identified)))
        if frame.ground_rgb is not None:
            draw(directory, rgb, frame)
        imu = imu_check(raw, front_rows[-1])
        imu_comparison = None
        if imu["available"] and imu["skew_ms"] <= 40.:
            corrected = detect_front_lane(rgb, projection, stamp_ns=stamp, arrived=arrival, clock_ns=clock,
                                          now=max(arrival, lower["arrived"]), epoch=epoch, lane_config=config,
                                          normal=imu["measurement_normal"], plane_source="measured IMU")
            scored, identified = evaluate_points(corrected.result, stripes, case["name"], len(front_rows)-1)
            imu_comparison = dict(state=corrected.result["state"], identified=bool(identified), error_mm=stats(
                [abs(r["error_mm"]) for r in scored if r["scored"]]))
        scans = load(directory/"scans.json")
        case_data.append(dict(case=case, front_fps=raw["cameras"]["front"]["ros_fps"],
                              line_fps=raw["cameras"]["line"]["ros_fps"],
                              lidar_hz=(len(scans)-1)*1e9/(scans[-1]["stamp_ns"]-scans[0]["stamp_ns"]),
                              imu=imu, imu_compensation_last_frame=imu_comparison,
                              tilt_sensitivity=sensitivity(projection, frame.result),
                              frames=results))
        print(case["name"], Counter(r["front"]["state"] for r in results),
              sum(r["identity"] for r in results), Counter(r["fusion"]["state"] for r in results), flush=True)
    save_csv(OUT/"frames.csv", frames)
    save_csv(OUT/"point_errors.csv", points)
    write(OUT/"detections.json", case_data)
    summary = dict(cases=len(case_data), frames=len(frames), paired=sum(r["front_state"] == "paired" for r in frames),
                   identified=sum(r["identified"] for r in frames),
                   paired_wrong_or_unscored=sum(r["front_state"] == "paired" and not r["identified"] for r in frames),
                   fusion=dict(Counter(r["fusion_state"] for r in frames)),
                   fusion_reasons=dict(Counter(r["fusion_reason"] for r in frames)),
                   errors=stats([abs(r["error_mm"]) for r in points if r["scored"]]),
                   timing={k: stats([row[k] for row in timings if row[k] is not None]) for k in timings[0]},
                   detector_sha256=hashlib.sha256((ROOT/"apps/robot_panel/front_lane_detection.py").read_bytes()).hexdigest(),
                   dynamic_error_bound_m=None, full_route_ready=False)
    write(OUT/"summary.json", summary)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), constrained_layout=True)
    for side in ("left", "right"):
        valid = [r for r in points if r["side"] == side and r["scored"]]
        axes[0].scatter([r["range_m"] for r in valid], [r["error_mm"] for r in valid], s=5, alpha=.22, label=side)
        axes[1].scatter([r["azimuth_deg"] for r in valid], [r["error_mm"] for r in valid], s=5, alpha=.22, label=side)
    axes[0].set_xlabel("Observed point distance, m")
    axes[1].set_xlabel("Robot-frame azimuth, degrees")
    for axis in axes:
        axis.set_ylabel("Signed stripe error against independent survey, mm")
        axis.grid(alpha=.25)
        axis.legend()
    fig.savefig(OUT/"front_errors.png", dpi=150)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
