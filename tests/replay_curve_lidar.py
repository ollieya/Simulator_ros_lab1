"""Replay both unchanged and experimental protection on all archived raw scans."""
from collections import Counter
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from curve_camera_evidence import Course
from robot_panel.curve_safety import ray_status, swept_sector
from robot_panel.lane_controller import LaneControllerConfig, lidar_corridor
from robot_panel.lidar_processing import RigidTransform


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"evidence/autorace_curve_calibration"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def approach_clearance():
    survey = load(ROOT/"evidence/autorace_curve/course_geometry.json")
    safety = load(ROOT/"evidence/autorace_curve_visibility/clearance.json")
    course = Course(survey)
    path = ROOT/"catkin_ws/src/turtlebot3_simulations/turtlebot3_gazebo/models/turtlebot3_autorace_2020/traffic_light_green/model.sdf"
    collision = ET.parse(path).find(".//collision")
    x, y, _, _, _, heading = map(float, collision.findtext("pose").split())
    a, b, _ = map(float, collision.findtext("geometry/box/size").split())
    hx = (a*abs(math.cos(heading))+b*abs(math.sin(heading)))/2
    hy = (a*abs(math.sin(heading))+b*abs(math.cos(heading)))/2
    low = np.array([x-hx, y-hy])
    high = np.array([x+hx, y+hy])
    poses = course.points(np.linspace(-.56, 0., 281)).mean(axis=1)
    c, s = math.cos(course.yaw), math.sin(course.yaw)
    distances = []
    for pos in poses:
        for a, b, c2, d in safety["rectangles"].values():
            corners = np.array([[a, b], [a, d], [c2, b], [c2, d]]) @ [[c, s], [-s, c]]+pos
            separation = np.maximum(np.maximum(low-corners.max(axis=0), corners.min(axis=0)-high), 0.)
            distances.append(float(np.linalg.norm(separation)))
    return dict(model_source=str(path.relative_to(ROOT)), nominal_conservative_xy_gap_m=min(distances),
                surveyed_distance_m=[-.56, 0.], path_physical_test=False,
                note="Static enclosing rectangles only. Does not authorize crossing the live protected corridor.")


def main():
    config = LaneControllerConfig.load()
    radius = load(ROOT/"evidence/autorace_curve/course_geometry.json")["radius_midpoints_equal_tangent_m"]
    paths = sorted(p for root in (ROOT/"evidence/autorace_curve_visibility", OUT)
                   for p in root.rglob("scans.json") if (p.parent/"stationary.json").is_file())
    datasets = []
    for path in paths:
        data = load(path.parent/"stationary.json")
        tf = RigidTransform(tuple(data["scan_tf"]["translation"]), tuple(data["scan_tf"]["quaternion"]))
        observed = []
        for scan in load(path):
            ranges, masks = ray_status(scan)
            finite = masks["return_in_range"]
            angles = scan["angle_min"]+scan["angle_increment"]*np.flatnonzero(finite)
            old_scan = dict(state="live", stamp_ns=scan["stamp_ns"], arrived=scan["arrived"],
                            safety_points=[tf.xy(d*math.cos(a), d*math.sin(a)) for d, a in zip(ranges[finite], angles)])
            decisions = {}
            for label, k in (("straight", 0.), ("turn", 1/radius)):
                old = lidar_corridor(old_scan, scan["arrived"], scan["clock_ns"], .01, .01*k, config)
                new = swept_sector(scan, tf, .01, k, now=scan["arrived"], clock_ns=scan["clock_ns"],
                                   gazebo_no_return=True)
                decisions[label] = dict(legacy=old["reason"], legacy_clear=old["clear"],
                                        experimental=new["reason"], experimental_clear=new["clear"],
                                        sector_count=new.get("sector_rays"))
            observed.append(dict(stamp_ns=scan["stamp_ns"], signed_ros_age_ms=(scan["clock_ns"]-scan["stamp_ns"])/1e6,
                                 statuses={k: int(v.sum()) for k, v in masks.items()}, decisions=decisions))
        datasets.append(dict(source=str(path.relative_to(ROOT)), rows=observed))
    counts = Counter((r["decisions"]["straight"]["legacy_clear"], r["decisions"]["straight"]["experimental_clear"])
                     for station in datasets for r in station["rows"])
    summary = dict(datasets=len(datasets), scans=sum(len(station["rows"]) for station in datasets),
                   straight_comparison={str(k): v for k, v in counts.items()},
                   approach=approach_clearance(), applied_to_runtime=False, samples=datasets)
    (OUT/"lidar_replay.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print({k: v for k, v in summary.items() if k != "samples"})


if __name__ == "__main__":
    main()
