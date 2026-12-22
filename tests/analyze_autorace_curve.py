"""Replay saved Gazebo pixels and evaluate the official texture offline."""
import csv
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from robot_panel.autorace_mission import confirmed_direction
from robot_panel.curve_geometry import observe_curve, pursuit_curvature
from robot_panel.lane_detection import LaneDetector, color_masks, draw_lane_overlay
from robot_panel.object_detection import DIRECTION_SIGNS, ObjectDetector, iou
from robot_panel.perspective_correction import PerspectiveCalibrations


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence/autorace_curve"
PREVIOUS = ROOT / "evidence/autorace_mission"
GAZEBO = ROOT / "catkin_ws/src/turtlebot3_simulations/turtlebot3_gazebo"
COURSE = GAZEBO / "models/turtlebot3_autorace_2020/course"


def read_rgb(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Missing evidence image {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_rgb(path, image):
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise IOError(f"Cannot write {path}")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")


def measure_texture():
    """Measure this file's specific corner. UV intervals denote pixel centres."""
    path = COURSE / "materials/textures/course.png"
    # The Gazebo plane maps the top of the texture to positive local Y.
    # Flipping the array here lets pixel rows increase with local Y.
    texture = read_rgb(path)[::-1]
    height, width = texture.shape[:2]
    world = ET.parse(str(GAZEBO / "worlds/turtlebot3_autorace_2020.world"))
    include = next(node for node in world.findall(".//include") if
                   node.findtext("uri") == "model://turtlebot3_autorace_2020/course")
    tx, ty, _, _, _, yaw = map(float, include.findtext("pose").split())
    sx, sy = map(float, ET.parse(str(COURSE / "model.sdf")).findtext(".//visual/geometry/plane/size").split())
    rotation = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])

    def local(uv):
        return ((np.asarray(uv)+.5)/[width, height]-.5)*[sx, sy]

    def to_world(xy):
        return xy @ rotation.T + [tx, ty]

    red, green, blue = texture.transpose(2, 0, 1)
    yellow = (red > 180) & (green > 180) & (blue < 90)
    white = texture.min(axis=2) > 180

    # Sample the tangent centre lines away from the corner and the other lanes.
    horizontal = [np.argwhere(mask[430:, 75:135])[:, 0]+430 for mask in (yellow, white)]
    vertical = [np.argwhere(mask[385:431, :65])[:, 1] for mask in (yellow, white)]
    y_stripes = np.array([local([0, np.median(rows)])[1] for rows in horizontal])
    x_stripes = np.array([local([np.median(cols), 0])[0] for cols in vertical])

    def arc_samples(mask, rows, stop_x):
        points = []
        for v in rows:
            hits = np.flatnonzero(mask[v, :stop_x])
            if 1 <= len(hits) <= 9:
                points.append([np.median(hits), v])
        return local(points)

    # The yellow and white quarter circles have different centres. Constrain
    # each fit by its own incoming and outgoing straight tangent.
    samples = [arc_samples(yellow, range(438, 449), 66), arc_samples(white, range(443, 479), 60)]
    centres, radii, arc_residual = [], [], []
    for points, x, y in zip(samples, x_stripes, y_stripes):
        a, b = points[:, 0]-x, y-points[:, 1]
        keep = (a > .004) & (b > .004)
        r = float(np.median((a+b)[keep]+np.sqrt(2*a[keep]*b[keep])))
        centre = np.array([x+r, y-r])
        centres.append(centre)
        radii.append(r)
        arc_residual.append(float(np.sqrt(np.mean((np.linalg.norm(points-centre, axis=1)-r)**2))))
    nominal_radius = float(np.mean(radii))
    entry_width, exit_width = float(abs(np.diff(y_stripes)[0])), float(abs(np.diff(x_stripes)[0]))
    angles = np.linspace(math.pi/2, math.pi, 91)
    basis = np.column_stack((np.cos(angles), np.sin(angles)))
    axis_uv = lambda xy: (xy/[sx, sy]+.5)*[width, height]-.5
    stripes = [centre+radius*basis for centre, radius in zip(centres, radii)]
    nominal_axis = np.mean(stripes, axis=0)
    arc = to_world(nominal_axis)
    c03_report = json.loads((PREVIOUS / "C_prefix_03/report.json").read_text(encoding="utf-8"))
    truth = np.asarray([row["pose"] for row in c03_report["truth"]])
    robot_local = (truth[:, :2]-[tx, ty]) @ rotation
    axis_errors = robot_local[:, 1]-y_stripes.mean()
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    ax.imshow(texture, extent=(0, width, height, 0), interpolation="nearest")
    plotted = axis_uv(nominal_axis)
    ax.plot(*plotted.T, color="cyan", ls="--", lw=1.5, label="Midpoints at equal stripe tangent angles")
    for stripe, color in zip(stripes, ("#f8a92b", "#a3bbf4")):
        sample = axis_uv(stripe)
        ax.plot(*sample.T, color=color, lw=1.1)
        ax.scatter(*sample[0], c=color, s=26)
    ax.plot(*axis_uv(robot_local).T, color="#e973dd", lw=2, label="C03 actual Gazebo path")
    ax.set(xlim=(175, 5), ylim=(494, 373), xlabel="Texture u (robot starts towards decreasing u)",
           ylabel="Row after vertical flip", title="Official AutoRace 2020: first left bend and recorded C03 prefix")
    ax.legend(loc="upper left")
    fig.savefig(OUT / "course_first_curve.png", dpi=150)
    plt.close(fig)

    # Conservative envelope from the original Burger URDF collision box and
    # wheels. This is a nominal geometrical allowance, not measured clearance.
    outer_sweep = max(math.hypot(nominal_radius+.070, .102),
                      math.hypot(nominal_radius+.089, .033))-nominal_radius
    tangent_separation = float(abs(centres[0][0]-centres[1][0]))
    return dict(texture=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                original_image_size=[width, height], plane_size_m=[sx, sy], world_yaw_rad=yaw,
                uv_local_axes="x = 4*(u-0.5), y = 4*(0.5-v), normalized source UV",
                direction="LEFT", stripe_order=["yellow", "white"], fitted_circle_centers_m=to_world(centres).tolist(),
                radii_m=radii, longitudinal_tangent_separation_m=tangent_separation,
                stripe_entry_xy_m=[to_world(stripe[0]).tolist() for stripe in stripes],
                radius_midpoints_equal_tangent_m=nominal_radius, nominal_angle_deg=90,
                arc_rms_m=arc_residual, entry_width_m=entry_width, exit_width_m=exit_width,
                equal_tangent_midpoint_xy_m=arc[len(arc)//2].tolist(), exit_xy_m=arc[-1].tolist(),
                entry_straight_center_y_m=float(to_world([0, y_stripes.mean()])[1]),
                approach_end_xy_m=truth[-1, :2].tolist(),
                approach_end_to_yellow_tangent_m=float(robot_local[-1, 0]-centres[0][0]),
                approach_end_to_white_tangent_m=float(robot_local[-1, 0]-centres[1][0]),
                c03_max_abs_lateral_to_texture_m=float(np.max(np.abs(axis_errors))),
                c03_truth_yaw_change_deg=math.degrees(float(truth[-1, 2]-truth[0, 2])),
                ideal_outer_collision_sweep_m=outer_sweep,
                ideal_min_width_allowance_to_paint_centers_m=entry_width/2-outer_sweep,
                ideal_omega_at_0_01_m_s_rad_s=.01/nominal_radius)


def verify_texture_mapping():
    """Cross-check both UV orientations against actual calibrated camera pixels."""
    calibration = PerspectiveCalibrations().get("line")
    detector = LaneDetector()
    x, y = np.meshgrid(.12+(479-np.arange(480))/calibration.ppm,
                       (calibration.reference_x-np.arange(640))/calibration.ppm, indexing="ij")
    source = read_rgb(COURSE / "materials/textures/course.png")
    old = read_rgb(PREVIOUS / "course_original_texture.png")
    results = {}
    for name in ("A_stationary", "A_mid_curve", "A_exit_stationary"):
        directory = OUT / name
        pose = json.loads((directory / "stationary.json").read_text(encoding="utf-8"))["evaluator_pose"]
        yaw = 2*math.atan2(pose["qz"], pose["qw"])
        wx = pose["x"]+math.cos(yaw)*x-math.sin(yaw)*y
        wy = pose["y"]+math.sin(yaw)*x+math.cos(yaw)*y
        angle = -3.14
        u = .5+(math.cos(angle)*wx+math.sin(angle)*wy)/4
        v = (-math.sin(angle)*wx+math.cos(angle)*wy)/4
        real, valid = calibration.warp(read_rgb(directory / "line_07.png"))
        measured = color_masks(real, detector.config, valid)
        overlays = [real.copy()]
        scores = {}
        for label, texture, sign in (("2020_flip_v", source, -1), ("2020_unflipped", source, 1),
                                     ("earlier_texture_flip_v", old, -1)):
            height, width = texture.shape[:2]
            expected = cv2.remap(texture, (u*width-.5).astype(np.float32),
                                 ((.5+sign*v)*height-.5).astype(np.float32), cv2.INTER_LINEAR)
            predicted = color_masks(expected, detector.config, valid)
            scores[label] = {}
            for color in ("yellow", "white"):
                a, b = measured[color], predicted[color]
                distance = None
                if a.any() and b.any():
                    d1 = cv2.distanceTransform(255-a, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[b != 0]
                    d2 = cv2.distanceTransform(255-b, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[a != 0]
                    distance = np.percentile(np.r_[d1, d2], [50, 90]).tolist()
                scores[label][color] = dict(symmetric_pixel_distance_p50_p90=distance,
                                            measured_pixels=int(np.count_nonzero(a)),
                                            predicted_pixels=int(np.count_nonzero(b)))
            overlays.append(expected)
        for overlay, label in zip(overlays, ("Gazebo line BEV", *scores)):
            overlay[~valid] = (48, 34, 55)
            cv2.putText(overlay, label, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, .5, (230, 230, 230), 1, cv2.LINE_AA)
        save_rgb(OUT / f"{name}_texture_check.png", np.hstack(overlays))
        results[name] = scores
    write_json(OUT / "texture_check.json", results)


def replay_lane():
    calibration = PerspectiveCalibrations().get("line")
    detector = LaneDetector()
    bounds = json.loads((ROOT / "config/camera_perspective.json").read_text())["cameras"]["line"]["ground_bounds_m"]
    far = bounds["far"]
    cases = [("C03", PREVIOUS / "C_prefix_03/line_raw.png"),
             ("C04", PREVIOUS / "C_prefix_04_planned_stop/line_raw.png")]
    cases += [(directory.name, directory / "line_07.png") for directory in sorted(OUT.glob("A_*"))
              if "sign_scene" not in directory.name and (directory / "stationary.json").exists()]
    results = {}
    for name, path in cases:
        bev, valid = calibration.warp(read_rgb(path))
        legacy = detector.detect(bev, "line", "bev", valid, calibration.reference_x)
        observed, masks = observe_curve(bev, valid, calibration, detector.config, far)
        result = legacy.result
        local_start, local_end = 140, 390
        limited = legacy.roi_mask.copy()
        limited[:local_start] = False
        limited[local_end:] = False
        near_masks = color_masks(bev, detector.config, limited)
        near = [detector._boundary(near_masks[color], limited, color, calibration.reference_x, 380)
                for color in ("yellow", "white")]
        result["analysis_only_near_roi"] = dict(rows=[local_start, local_end], left=near[0], right=near[1])

        def pixel(point):
            forward, left = point
            return round(calibration.reference_x-left*calibration.ppm), round((far-forward)*calibration.ppm)

        overlay = draw_lane_overlay(bev, legacy, show_roi=True)
        new = bev.copy()
        new[~valid] = (48, 34, 55)
        for section in observed["sections"]:
            a, b, center = (pixel(section[key]) for key in ("left", "right", "center"))
            cv2.line(new, a, b, (210, 143, 50), 1, cv2.LINE_AA)
            cv2.circle(new, center, 3, (40, 235, 200), -1)
        rejected = observed["rejected"]
        if rejected:
            cv2.drawMarker(new, pixel(rejected["origin"]), (245, 75, 75), cv2.MARKER_TILTED_CROSS, 22, 2)
            cv2.putText(new, "Red X: " + rejected["reason"], (8, 468), cv2.FONT_HERSHEY_SIMPLEX,
                        .48, (245, 130, 130), 1, cv2.LINE_AA)
        for canvas, title in ((overlay, f"Legacy {result['state']} Q={result['quality']:.3f}"),
                              (new, f"Sections: {observed['state']} Qg={observed['quality']:.3f}")):
            cv2.rectangle(canvas, (0, 0), (640, 28), (17, 18, 23), -1)
            cv2.putText(canvas, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .53, (230, 230, 230), 1, cv2.LINE_AA)
        mask_rgb = np.zeros_like(bev)
        mask_rgb[~valid] = (48, 34, 55)
        mask_rgb[(masks["yellow"] != 0) & ~legacy.roi_mask] = (255, 98, 48)
        mask_rgb[(masks["white"] != 0) & ~legacy.roi_mask] = (170, 105, 230)
        mask_rgb[legacy.yellow_mask != 0] = (255, 225, 0)
        mask_rgb[legacy.white_mask != 0] = (255, 255, 255)
        cv2.putText(mask_rgb, "HSV masks: orange/purple paint outside legacy ROI", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, .48, (230, 230, 230), 1, cv2.LINE_AA)
        save_rgb(OUT / f"{name}_lane_replay.png", np.hstack((overlay, mask_rgb, new)))

        if observed["continuation"] is not None:
            target = next((section["center"] for section in observed["sections"]
                           if math.hypot(*section["center"]) >= .30), None)
            if target:
                curvature = pursuit_curvature(target)
                observed["pursuit_preview"] = dict(target_xy_m=target, curvature_m_inv=curvature,
                                                    omega_at_0_01_m_s_rad_s=.01*curvature)
        results[name] = dict(frame=str(path.relative_to(ROOT)), legacy=result, metric_sections=observed)
    write_json(OUT / "lane_replay.json", results)
    return results


def plot_previous_motion():
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for name, label in (("C_prefix_03", "C03"), ("C_prefix_04_planned_stop", "C04")):
        old = PREVIOUS / name
        report = json.loads((old / "report.json").read_text(encoding="utf-8"))
        with (old / "timeline.csv").open(newline="") as stream:
            timeline = list(csv.DictReader(stream))
        t = [float(row["wall_s"]) for row in timeline]
        time_zero = report["samples"][0]["wall"]
        tc = [row["wall"]-time_zero for row in report["commands"]]
        axes[0, 0].plot(t, [float(row["Q"]) for row in timeline], label=label)
        for axis, key in ((axes[0, 1], "v"), (axes[1, 0], "omega")):
            axis.step(tc, [row[key] for row in report["commands"]], where="post", label=label)
        poses = np.asarray([row["pose"] for row in report["truth"]])
        axes[1, 1].plot(poses[:, 0], 1000*(poses[:, 1]+1.747), label=label)
    axes[0, 0].axhline(.65, c="red", linestyle="--", label="unchanged threshold")
    for axis, title in zip(axes.flat, ("Legacy lane Q", "Published v, m/s", "Published omega, rad/s", "Gazebo trajectory")):
        axis.set_title(title)
        axis.grid(alpha=.3)
        axis.legend()
    for axis in (axes[0, 0], axes[0, 1], axes[1, 0]):
        axis.set_xlabel("Wall time, s")
    axes[1, 1].set(xlabel="World X, m", ylabel="World Y relative to -1.747 m, mm")
    fig.suptitle("Previous physical prefix trials; no motion in the present investigation")
    fig.savefig(OUT / "previous_trials.png", dpi=150)
    plt.close(fig)


def replay_signs():
    detector = ObjectDetector()
    results = {}
    annotations = json.loads((OUT / "sign_labels.json").read_text(encoding="utf-8"))
    for name, annotation in annotations.items():
        directory = OUT / name
        rows = json.loads((directory / "stationary.json").read_text(encoding="utf-8"))["cameras"]["front"]["samples"]
        detector.reset()
        details = []
        for i, row in enumerate(rows):
            rgb = read_rgb(directory / f"front_{i:02}.png")
            frame = detector.detect(rgb, row["stamp_ns"], row["arrived"], i)
            direction = confirmed_direction(frame.result, row["arrived"], row["clock_ns"], .6)
            signs = [obj for obj in frame.result["objects"] if obj["type"] in DIRECTION_SIGNS]
            details.append(dict(stamp_ns=row["stamp_ns"], direction=direction, signs=signs,
                                candidates=frame.candidates))
        reference = annotation.get("visible_face_bbox")
        final = details[-1]
        best = next((s for s in final["signs"] if s["type"] == final["direction"]), None)
        overlap = iou(reference, best["bbox"]) if reference and best else None
        for sign in final["signs"]:
            x, y, w, h = sign["bbox"]
            cv2.rectangle(rgb, (x, y), (x+w-1, y+h-1), (50, 240, 180), 1)
            cv2.putText(rgb, f"{sign['type']} {sign['quality']:.2f}", (x, max(12, y-4)),
                        cv2.FONT_HERSHEY_SIMPLEX, .38, (50, 240, 180), 1, cv2.LINE_AA)
        save_rgb(OUT / f"{name}_sign.png", rgb)
        expected = annotation.get("direction")
        sequence_ok = all(r["direction"] == (None if i < 2 else expected) for i, r in enumerate(details))
        results[name] = dict(reference=annotation, final_bbox_iou=overlap, frames=details,
                             passed=sequence_ok and (not expected or overlap is not None and overlap >= .7))
    negatives = []
    for pattern in ("empty_fixture.png", "traffic_noentry_*.png", "traffic_construction_*.png",
                    "traffic_parking_*.png", "traffic_stop_*.png", "traffic_light_*.png", "traffic_tunnel_*.png"):
        files = sorted(p for p in (ROOT / "evidence/objects").glob(pattern)
                       if p.name == "empty_fixture.png" or p.stem.rsplit("_", 1)[-1] in ("0", "1", "2"))
        for i, path in enumerate(files):
            if i % 3 == 0:
                detector.reset()
            stamp = 1000000000+i*100000000
            now = stamp/1e9
            frame = detector.detect(read_rgb(path), stamp, now, i)
            signs = [obj for obj in frame.result["objects"] if obj["type"] in DIRECTION_SIGNS]
            negatives.append(dict(file=path.name, direction=confirmed_direction(frame.result, now, stamp, .6),
                                  false_confirmed=any(obj["validity"] != "ambiguous" for obj in signs)))
    write_json(OUT / "sign_replay.json", dict(scenes=results, negative_frames=negatives))
    return results, negatives


def replay_c03_front():
    source = PREVIOUS / "C_prefix_03"
    report = json.loads((source / "report.json").read_text(encoding="utf-8"))
    detector = ObjectDetector()
    observations = []
    for index, row in enumerate(report["saved_frames"]):
        original = row["objects"]
        # The first files predate object analysis. Use one controlled replay
        # timeline for all real images and retain original metadata separately.
        stamp = 1000000000+index*100000000
        frame = detector.detect(read_rgb(source / row["file"]), stamp, index*.1, row["version"])
        observations.append(dict(file=row["file"], replay_stamp_ns=stamp,
                                 original_object_stamp_ns=original.get("stamp_ns"),
                                 source_version=row["version"], objects=frame.result["objects"]))
    write_json(OUT / "C03_front_replay.json", observations)


def main():
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    geometry = measure_texture()
    write_json(OUT / "course_geometry.json", geometry)
    verify_texture_mapping()
    lane = replay_lane()
    plot_previous_motion()
    signs, negatives = replay_signs()
    replay_c03_front()
    print(json.dumps(dict(geometry=geometry, lanes={k: dict(
        Q=v["legacy"]["quality"], state=v["metric_sections"]["state"],
        Qg=v["metric_sections"]["quality"], sections=len(v["metric_sections"]["sections"]))
        for k, v in lane.items()}, signs={k: dict(passed=v["passed"], final=v["frames"][-1]["direction"],
        bbox_iou=v["final_bbox_iou"]) for k, v in signs.items()},
        negative_count=len(negatives), negative_false=sum(r["false_confirmed"] for r in negatives)), indent=2))
    if not all(scene["passed"] for scene in signs.values()) or any(row["false_confirmed"] for row in negatives):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
