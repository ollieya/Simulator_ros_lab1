"""Reproducible replay of the ten stock-world stations; no ROS control."""
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np

from curve_camera_evidence import Course, OFFSETS, mask_overlay, project, quaternion_matrix, sample_stripes
from robot_panel.curve_geometry import observe_curve, pursuit_curvature
from robot_panel.curve_safety import collision_rectangles, footprint_clearance, ray_status, swept_sector
from robot_panel.lane_controller import LaneControllerConfig, desired_speeds, lidar_corridor
from robot_panel.lane_detection import LaneDetector, color_masks
from robot_panel.lidar_processing import RigidTransform
from robot_panel.object_detection import ObjectConfig
from robot_panel.perspective_correction import PerspectiveCalibrations


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence/autorace_curve_visibility"
SENSORS = ("line_raw", "line_bev", "front_ray")
COLORS = ("#2781a4", "#6f4cab", "#e47a32", "#308469")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")


def read_rgb(path):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Missing real RGB frame {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def intervals(offsets, mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [[float(offsets[a]), float(offsets[b-1])] for a, b in zip(edges[::2], edges[1::2])]


def describe(offsets, mask):
    return dict(left=intervals(offsets, mask[:, 0]), right=intervals(offsets, mask[:, 1]),
                both=intervals(offsets, mask.all(axis=1)))


def yaw_from_pose(pose):
    rotation = quaternion_matrix(pose["quaternion"])
    return math.atan2(rotation[1, 0], rotation[0, 0])


def station_camera(directory, data, course, distance, detector, calibration, lens, far):
    pose = data["independent_trajectory"][-1]
    rotation = quaternion_matrix(pose["quaternion"])
    yaw = yaw_from_pose(pose)
    c, s = math.cos(yaw), math.sin(yaw)
    # The evaluated 25 cm of the straight after the arc stay in this survey.
    offsets = np.round(np.arange(.0, min(.54, course.length+.25-distance), .01), 5)
    path = offsets+distance
    heading = course.tangents(path)
    normals = np.column_stack((-np.sin(heading), np.cos(heading)))
    world = course.points(path)[:, :, None] + normals[:, None, None]*OFFSETS[None, None, :, None]
    xy = (world-[pose["x"], pose["y"]]) @ [[c, -s], [s, c]]
    projected = {key: project(xy, key, data, lens, calibration.ppm, calibration.reference_x, far)
                 for key in SENSORS}
    results = {key: [] for key in SENSORS}
    models = []
    for frame in range(8):
        line = read_rgb(directory / f"line_{frame:02}.png")
        front = read_rgb(directory / f"front_{frame:02}.png")
        bev, valid = calibration.warp(line)
        models.append(observe_curve(bev, valid, calibration, detector.config, far)[0])
        images = (line, bev, front)
        masks = (np.ones(line.shape[:2], bool), valid, np.ones(front.shape[:2], bool))
        for sensor, rgb, valid in zip(SENSORS, images, masks):
            uv, eligible = projected[sensor]
            hits, thickness = sample_stripes(uv, eligible, color_masks(rgb, detector.config, valid), valid)
            results[sensor].append(dict(hits=hits, thickness=thickness))
    views = []
    stats, confirmed = {}, {}
    for sensor, rgb in zip(SENSORS, images):
        samples = np.array([row["hits"] for row in results[sensor]])
        thickness = np.array([row["thickness"] for row in results[sensor]])
        counts = np.isfinite(samples).sum(axis=0)
        stable = counts >= 6
        confirmed[sensor] = stable
        nearest = (offsets >= .05) & (offsets <= .20)
        errors = np.abs(samples[:, stable & nearest[:, None]])
        errors = errors[np.isfinite(errors)]
        uv, eligible = projected[sensor]
        center_uv = np.rint(uv[:, :, len(OFFSETS)//2]).astype(int)
        center_valid = (eligible[:, :, len(OFFSETS)//2] & (center_uv[..., 0] >= 1) &
                        (center_uv[..., 0] < rgb.shape[1]-1) & (center_uv[..., 1] >= 1) &
                        (center_uv[..., 1] < rgb.shape[0]-1))
        if sensor == "line_bev":
            _, bev_mask = calibration.warp(line)
            x, y = np.moveaxis(center_uv, -1, 0)
            center_valid &= bev_mask[y.clip(0, 479), x.clip(0, 639)]
        stats[sensor] = dict(intervals_m=describe(offsets, stable), in_image_m=describe(offsets, center_valid),
                             pair_near_samples=int((stable.all(axis=1) & nearest).sum()),
                             near_samples=int(nearest.sum()),
                             p95_abs_near_residual_m=float(np.percentile(errors, 95)) if len(errors) else None,
                             median_paint_width_m=float(np.nanmedian(thickness)) if np.isfinite(thickness).any() else None,
                             support_counts=counts.tolist())
        overlay = mask_overlay(rgb, uv, eligible, stable)
        if overlay.shape[1] != 640:
            overlay = cv2.resize(overlay, (640, 480), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(overlay, (0, 0), (640, 27), (25, 30, 38), -1)
        cv2.putText(overlay, sensor, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, .55, (240, 240, 240), 1, cv2.LINE_AA)
        views.append(overlay)
    stable = confirmed["line_raw"] | confirmed["front_ray"]
    stats["union"] = dict(intervals_m=describe(offsets, stable), pair_near_samples=int((stable.all(axis=1) & nearest).sum()),
                          near_samples=int(nearest.sum()))
    # Evaluate steering geometry on real paired detections around the known
    # survey transects. This association uses truth and is diagnostic only.
    front = np.array([row["hits"] for row in results["front_ray"]])
    preview = None
    preferred = np.argsort(np.abs(offsets-.20))
    for index in preferred:
        if not .16 <= offsets[index] <= .23 or not confirmed["front_ray"][index].all():
            continue
        centre = xy[index, :, len(OFFSETS)//2].mean(axis=0)
        normal = normals[index] @ [[c, -s], [s, c]]
        target = centre + float(np.nanmedian(front[:, index], axis=0).mean())*normal
        if target[0] < .16:
            continue
        curvature = pursuit_curvature(target)
        preview = dict(target_xy_m=target.tolist(), target_s_ahead_m=float(offsets[index]), curvature_m_inv=float(curvature),
                       omega_at_0_01_m_s_rad_s=float(.01*curvature),
                       within_proposed_curvature_limit=bool(abs(curvature) <= 4.2))
        break
    image = np.hstack(views)
    cv2.imwrite(str(directory / "visibility.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    return dict(cameras=stats, offsets_m=offsets.tolist(),
                curve_models=models, legacy_q=[s["legacy_lane"]["quality"] for s in data["cameras"]["line"]["samples"]],
                legacy_states=[s["legacy_lane"]["state"] for s in data["cameras"]["line"]["samples"]],
                survey_conditioned_steering_preview=preview,
                optical_pitch_deg=math.degrees(math.asin(-rotation[2, 0])))


def station_lidar(directory, data, config, curvature):
    scans = read_json(directory / "scans.json")
    tf = RigidTransform(tuple(data["scan_tf"]["translation"]), tuple(data["scan_tf"]["quaternion"]))
    variants = {}
    for scan in scans:
        ranges, masks = ray_status(scan)
        finite = masks["return_in_range"]
        angles = scan["angle_min"]+scan["angle_increment"]*np.arange(len(ranges))
        points = [tf.xy(r*math.cos(a), r*math.sin(a)) for r, a in zip(ranges[finite], angles[finite])]
        old = dict(state="live", arrived=scan["arrived"], stamp_ns=scan["stamp_ns"], safety_points=points)
        for name, k in (("straight", 0.), ("curve", curvature)):
            legacy = lidar_corridor(old, scan["arrived"], scan["clock_ns"], .01, .01*k, config)
            proposal = swept_sector(scan, tf, .01, k, now=scan["arrived"], clock_ns=scan["clock_ns"],
                                    gazebo_no_return=True)
            unverified = swept_sector(scan, tf, .01, k, now=scan["arrived"], clock_ns=scan["clock_ns"])
            variants.setdefault(name, []).append(dict(legacy=legacy, proposal=proposal,
                                                      no_return_unverified=unverified["clear"]))
        scan["status_counts"] = {key: int(value.sum()) for key, value in masks.items()}
        scan["minimum_range_m"] = float(ranges[finite].min()) if finite.any() else None
        if points:
            x, y = min(points, key=lambda p: math.hypot(*p))
            pose = data["independent_trajectory"][-1]
            angle = yaw_from_pose(pose)
            c, s = math.cos(angle), math.sin(angle)
            scan["nearest_return_world_xy_m"] = [pose["x"]+c*x-s*y, pose["y"]+s*x+c*y]
    return dict(scans=[{key: scan[key] for key in ("stamp_ns", "status_counts", "minimum_range_m",
                                                 "nearest_return_world_xy_m") if key in scan} for scan in scans],
                frequency_hz=(len(scans)-1)*1e9/(scans[-1]["stamp_ns"]-scans[0]["stamp_ns"]),
                variants=variants)


def paint_allowance(survey):
    image = read_rgb(ROOT / survey["texture"])
    height, width = image.shape[:2]
    masks = color_masks(image, LaneDetector().config, np.ones((height, width), bool))
    strips = [(masks["yellow"][40:54, 95:130], 4/height), (masks["white"][10:22, 95:130], 4/height),
              (masks["yellow"][70:103, 43:54].T, 4/width), (masks["white"][70:103, 10:22].T, 4/width)]
    measured = [float((strip != 0).sum(axis=0).max()*resolution) for strip, resolution in strips]
    return measured, (max(measured)+max(4/height, 4/width))/2


def clearances(course, survey, rows):
    urdf = (OUT / "robot_description.urdf").read_text(encoding="utf-8")
    rectangles = collision_rectangles(urdf)
    paths = np.linspace(-.20, course.length+.07, 335)
    v = .01
    radii = [math.hypot(x, y) for x0, y0, x1, y1 in rectangles.values()
             for x in (x0, x1) for y in (y0, y1)]
    sampling = (paths[1]-paths[0])/2*(1+max(radii)/course.radius)
    width = min(survey["entry_width_m"], survey["exit_width_m"])
    paint_widths, paint_half = paint_allowance(survey)
    nominal = footprint_clearance(rectangles, course.nominal_poses(paths), course.radius, width, paint_half, 0., sampling)
    static = footprint_clearance(rectangles, course.local([row["pose"] for row in rows]), course.radius,
                                 width, paint_half, 0., 0.)
    cameras = [row["vision"]["cameras"][key]["p95_abs_near_residual_m"] for row in rows
               for key in SENSORS if row["vision"]["cameras"][key]["p95_abs_near_residual_m"] is not None]
    r2 = read_json(ROOT / "evidence/navigation_stability/curve_metrics.json")
    terms = dict(camera_p95_max_m=max(cameras, default=0.),
                 survey_allowance_m=.006,
                 latency_lease_brake_m=(v*(.6+.35)+v*v/(2*.03))*(1+max(radii)/course.radius),
                 r2_lateral_stress_proxy_m=r2["base_centreline_abs_m"]["maximum"],
                 slip_sensitivity_m=.005, control_reserve_m=.005)
    uncertainty = sum(terms.values())
    return dict(rectangles=rectangles, path_m=paths.tolist(), nominal=nominal, static=static,
                paint_widths_m=paint_widths, paint_half_allowance_m=paint_half,
                width_m=width, stress_terms_m=terms, stress_budget_m=uncertainty,
                stress_min_margin_m=nominal["geometric_margin_m"]-uncertainty,
                heading_only_10deg_envelope_m=2*max(radii)*math.sin(math.radians(5)),
                dynamic_uncertainty_certified=False)


def plots(course, rows, safety):
    stations = [row["distance_m"] for row in rows]
    labels = [f'{r["angle_deg"]:g}°' if .0 <= r["distance_m"] <= course.length+.001
              else f'{r["distance_m"]:+.2f} m' if r["distance_m"] < 0 else '+7 cm' for r in rows]
    fig, (plan, bands) = plt.subplots(1, 2, figsize=(14, 7.3), gridspec_kw={"width_ratios": [1, 1.16]})
    s = np.linspace(-.24, course.length+.24, 300)
    stripes = course.points(s)
    for side, color, label in ((0, "#cc9b10", "Yellow paint axis"), (1, "#677585", "White paint axis")):
        plan.plot(*stripes[:, side].T, color=color, lw=2, label=label)
    plan.plot(*stripes.mean(axis=1).T, ls="--", color="#85858a", lw=1, label="Nominal centre")
    for i, row in enumerate(rows):
        x, y, angle = row["pose"]
        plan.plot(x, y, "o", ms=4, color="#202a37")
        plan.annotate(str(i), (x, y), xytext=(3, -12), textcoords="offset points", fontsize=8)
        if i in (2, 5, 8):
            c, sn = math.cos(angle), math.sin(angle)
            for x0, y0, x1, y1 in safety["rectangles"].values():
                xy = np.array([[x0, y0], [x0, y1], [x1, y1], [x1, y0]]) @ [[c, sn], [-sn, c]]+[x, y]
                plan.add_patch(Polygon(xy, color="#ee8258", alpha=.27))
    # Confirmed boundary segments viewed from the midpoint, with slight
    # colour separation off the stripe axis so the two cameras can be read.
    row = rows[5]
    for key, color, offset in (("line_raw", COLORS[0], -.011), ("front_ray", COLORS[2], .011)):
        for side, side_name in enumerate(("left", "right")):
            for lo, hi in row["vision"]["cameras"][key]["intervals_m"][side_name]:
                distances = row["distance_m"]+np.linspace(lo, hi, 12)
                theta = course.tangents(distances)
                xy = course.points(distances)[:, side] + offset*np.column_stack((-np.sin(theta), np.cos(theta)))
                plan.plot(*xy.T, color=color, lw=4, solid_capstyle="round")
        plan.plot([], [], color=color, lw=4, label=f"Visible stripe at station 5 · {key}")
    plan.set(xlabel="World X, m", ylabel="World Y, m", title="Stock course · station centres and projected collision shapes")
    plan.set_aspect("equal")
    plan.legend(fontsize=8, loc="upper left")
    plan.grid(alpha=.19)

    for i, row in enumerate(rows):
        for j, (key, color) in enumerate(zip((*SENSORS, "union"), COLORS)):
            height = i+(j-1.5)*.17
            view = row["vision"]["cameras"][key]
            for lo, hi in view["intervals_m"]["both"]:
                bands.barh(height, hi-lo+.01, left=lo-.005, height=.135, color=color)
    bands.axvspan(.05, .20, color="#e6eaef", alpha=.55, zorder=0)
    bands.set(yticks=range(len(rows)), yticklabels=[f'{i} · {label}' for i, label in enumerate(labels)],
              xlim=(-.005, .54), xlabel="Distance ahead along the surveyed axis, m", title="Both painted stripes confirmed in at least 6 of 8 frames")
    bands.invert_yaxis()
    for key, color in zip((*SENSORS, "union"), COLORS):
        bands.barh(-100, .1, color=color, label=key)
    bands.set_ylim(len(rows)-.4, -.6)
    bands.legend(loc="upper center", bbox_to_anchor=(.5, -.085), ncol=4, fontsize=8, frameon=False)
    bands.grid(axis="x", alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT / "visibility_map.png", dpi=165)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    q = [r["vision"]["legacy_q"] for r in rows]
    qg = [[m["quality"] for m in r["vision"]["curve_models"]] for r in rows]
    for values, label, color in ((q, "Legacy Q", COLORS[0]), (qg, "Diagnostic Qg", COLORS[1])):
        axes[0, 0].plot(stations, np.median(values, axis=1), "o-", label=label, color=color)
        axes[0, 0].fill_between(stations, np.min(values, axis=1), np.max(values, axis=1), alpha=.18, color=color)
    axes[0, 0].axhline(.65, color="#bc4654", ls="--", label="Legacy threshold")
    for key, color in zip(SENSORS, COLORS):
        values = [r["vision"]["cameras"][key]["p95_abs_near_residual_m"] for r in rows]
        axes[0, 1].plot(stations, [v*1000 if v is not None else np.nan for v in values], "o-", label=key, color=color)
    for i, r in enumerate(rows):
        counts = [v["status_counts"]["return_in_range"] for v in r["lidar"]["scans"]]
        axes[1, 0].vlines(stations[i], min(counts), max(counts), color=COLORS[0])
        axes[1, 0].plot(stations[i], np.median(counts), "o", color=COLORS[0])
    axes[1, 0].axhline(100, color="#bc4654", ls="--", label="Legacy minimum")
    margins = np.array(safety["nominal"]["margin_by_pose_m"])
    axes[1, 1].plot(safety["path_m"], margins*1000, color=COLORS[3], label="Geometric lower bound")
    axes[1, 1].plot(safety["path_m"], (margins-safety["stress_budget_m"])*1000, color="#bc4654", label="Stress budget")
    axes[1, 1].axhline(0, color="#50565f", ls="--")
    titles = ("Lane scores · 8 real frames", "Camera residual p95, mm", "Finite lidar returns · 8 scans", "Whole-body clearance, mm")
    for axis, title in zip(axes.ravel(), titles):
        axis.set(xlabel="Distance along axis from arc entry, m", title=title)
        axis.grid(alpha=.23)
        axis.legend(fontsize=8)
    fig.savefig(OUT / "quality_and_clearance.png", dpi=165)
    plt.close(fig)


def replay_r2(config):
    path = ROOT / "evidence/navigation_stability/curve_first/report.json"
    report = read_json(path)
    controls = [row["navigation"] for row in report["samples"] if row["navigation"]["state"] == "FOLLOWING"]
    delta = []
    for sample in controls:
        _, omega, speed = desired_speeds(sample["lateral_error_m"], sample["heading_error_deg"], config.data)
        delta.append(max(abs(omega-sample["virtual_omega"]), abs(speed-sample["virtual_v"])))
    if not delta or max(delta) > 1e-9:
        raise AssertionError("R=2 m archived controller outputs differ")
    write_json(OUT / "r2_controller_replay.json", dict(input=str(path.relative_to(ROOT)), following_samples=len(delta),
               gentle_curve_samples=sum(s["region"]["type"] == "GENTLE_CURVE" for s in controls),
               maximum_virtual_command_difference=max(delta), original_fixture_checks=report["checks"],
               original_wheel_path_m=report["travelled_m"], new_twist_messages=0))


def front_calibration_record(lens, rows):
    optical = read_json(OUT / rows[0]["name"] / "stationary.json")["camera_tf"]["front"]
    values = [row["vision"]["cameras"]["front_ray"]["p95_abs_near_residual_m"] for row in rows]
    if any(value is None for value in values):
        raise AssertionError("Missing front camera calibration observations")
    write_json(OUT / "front_ground_candidate.json", dict(
        status="offline survey cross-check; no runtime admission",
        projection="theta=atan2(hypot(ray.x,ray.y),ray.z); pixel radius=f*tan(theta/c2)",
        f_px=lens["source_size"][0]/(2*math.tan(lens["horizontal_fov_rad"]/(2*lens["c2"]))),
        c2=lens["c2"], centre_px=lens["centre_px"], source_size=lens["source_size"],
        tf_base_footprint_from_optical=optical, plane_z_m=0., minimum_distance_m=.10, maximum_distance_m=.75,
        stations=len(rows), p95_abs_residual_m_by_station=values,
        condition="known Gazebo evaluation pose and current course stripe surveyed offline; matched runs only",
        applied_to_production=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Print interim measurements without final plots")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    survey = read_json(ROOT / "evidence/autorace_curve/course_geometry.json")
    course = Course(survey)
    detector, config = LaneDetector(), LaneControllerConfig.load()
    calibration = PerspectiveCalibrations().get("line")
    lens = ObjectConfig.load().data["calibration"]
    far = read_json(ROOT / "config/camera_perspective.json")["cameras"]["line"]["ground_bounds_m"]["far"]
    rows, table = [], []
    for line in (OUT / "stations.tsv").read_text().splitlines():
        name, angle, distance, *_ = line.split("\t")
        distance, angle = float(distance), float(angle)
        directory = OUT / name
        if args.partial and not (directory / "stationary.json").exists():
            continue
        data = read_json(directory / "stationary.json")
        vision = station_camera(directory, data, course, distance, detector, calibration, lens, far)
        lidar = station_lidar(directory, data, config, 1/course.radius)
        pose = data["independent_trajectory"][-1]
        local = data["own_odometry"]["odometry"]
        if data["commands"] or data["cmd_vel_publishers"] or not local["stationary"]:
            raise RuntimeError(f"{name}: expected zero motion")
        truth = data["independent_trajectory"]
        drift = max(math.hypot(p["x"]-truth[0]["x"], p["y"]-truth[0]["y"]) for p in truth)
        rows.append(dict(name=name, angle_deg=angle, distance_m=distance, pose=[pose["x"], pose["y"], yaw_from_pose(pose)],
                         vision=vision, lidar=lidar, own_odom=local, maximum_drift_m=drift))
        curve = lidar["variants"]["curve"]
        proposed_sector = curve[-1]["proposal"].get("sector_status", {})
        stat = dict(station=name, angle_deg=angle, distance_m=distance,
                    legacy_Q=float(np.median(vision["legacy_q"])),
                    legacy_state=vision["legacy_states"][-1],
                    Qg=float(np.median([m["quality"] for m in vision["curve_models"]])),
                    paired_sections=int(np.median([len(m["sections"]) for m in vision["curve_models"]])),
                    legacy_returns=lidar["scans"][-1]["status_counts"]["return_in_range"],
                    no_return=lidar["scans"][-1]["status_counts"]["no_return"],
                    too_close=lidar["scans"][-1]["status_counts"]["too_close"],
                    sector_rays=curve[-1]["proposal"].get("sector_rays"),
                    sector_returns=proposed_sector.get("return_in_range"),
                    sector_no_return=proposed_sector.get("no_return"),
                    lidar_legacy_clear_frames=sum(v["legacy"]["clear"] for v in curve),
                    lidar_proposal_clear_frames=sum(v["proposal"]["clear"] for v in curve),
                    camera_front_fps=data["cameras"]["front"]["ros_fps"], camera_line_fps=data["cameras"]["line"]["ros_fps"],
                    scan_hz=lidar["frequency_hz"], own_odom_age_s=local["age_s"],
                    maximum_evaluator_drift_m=drift)
        for sensor, observation in vision["cameras"].items():
            stat[sensor+"_both_near"] = observation["pair_near_samples"]
            stat[sensor+"_best_pair_span_m"] = max((hi-lo for lo, hi in observation["intervals_m"]["both"]), default=0.)
        table.append(stat)
        print(name, f"Q={stat['legacy_Q']:.3f} Qg={stat['Qg']:.3f}",
              [stat[key+"_both_near"] for key in (*SENSORS, "union")],
              "lidar", stat["legacy_returns"], stat["no_return"], stat["lidar_proposal_clear_frames"], flush=True)
    if args.partial:
        write_json(OUT / "interim.json", rows)
        return
    safety = clearances(course, survey, rows)
    write_json(OUT / "observations.json", rows)
    write_json(OUT / "clearance.json", safety)
    front_calibration_record(lens, rows)
    write_json(OUT / "admission.json", dict(
        state="CURVE_BLOCKED", proposed_motion_authorized=False,
        station_count=len(rows), new_nonzero_commands=0, commanded_travel_m=0.,
        maximum_stationary_truth_drift_m=max(r["maximum_drift_m"] for r in rows),
        continuous_near_pair_at_all_stations=all(
            r["vision"]["cameras"]["union"]["pair_near_samples"] == r["vision"]["cameras"]["union"]["near_samples"]
            for r in rows),
        legacy_lidar_clear_at_every_station=all(t["lidar_legacy_clear_frames"] == 8 for t in table),
        candidate_same_plane_clear_at_every_station=all(t["lidar_proposal_clear_frames"] == 8 for t in table),
        dynamic_margin_certified=safety["dynamic_uncertainty_certified"],
        minimum_static_geometry_margin_m=safety["nominal"]["geometric_margin_m"],
        stress_min_margin_m=safety["stress_min_margin_m"],
        full_route_ready=read_json(ROOT / "config/autorace_mission.json")["full_route_ready"]))
    replay_r2(config)
    with (OUT / "visibility.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    plots(course, rows, safety)


if __name__ == "__main__":
    main()
