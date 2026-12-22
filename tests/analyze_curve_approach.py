"""Offline collision-envelope comparison for the archived traffic-light approach."""
from collections import Counter
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from evaluate_curve_calibration import quaternion_matrix
from profile_curve_optimization import OUT, ROOT, load
from replay_curve_lidar import approach_clearance
from robot_panel.curve_safety import swept_sector
from robot_panel.lidar_processing import RigidTransform


def world_points(points, yaw, xy):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.asarray(points) @ [[c, s], [-s, c]] + xy


def main():
    approach = approach_clearance()
    collision = ET.parse(ROOT/approach["model_source"]).find(".//collision")
    light = list(map(float, collision.findtext("pose").split()))
    size = list(map(float, collision.findtext("geometry/box/size").split()))
    a, b = np.asarray(size[:2])/2
    box = world_points([[-a, -b], [a, -b], [a, b], [-a, b]], light[-1], light[:2])
    lo, hi = box.min(axis=0), box.max(axis=0)
    clearance = load(ROOT/"evidence/autorace_curve_visibility/clearance.json")
    corners = np.asarray([[[a,b],[a,d],[c,b],[c,d]] for a,b,c,d in clearance["rectangles"].values()])
    radius = float(np.linalg.norm(corners, axis=-1).max())
    travel = .15 + .01*.35 + .01**2/(2*.03)
    distance = np.linspace(0, travel, 321)
    report = []
    for case in ("00_before_20cm", "01_before_6cm"):
        directory = ROOT/"evidence/autorace_curve_visibility"/case
        data = load(directory/"stationary.json")
        pose = data["independent_trajectory"][-1]
        rotation = quaternion_matrix(pose["quaternion"])
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        tf = RigidTransform(tuple(data["scan_tf"]["translation"]), tuple(data["scan_tf"]["quaternion"]))
        for k in (0., 1/.2519, -1/.2519):
            path = np.column_stack((distance, np.zeros_like(distance))) if k == 0 else np.column_stack(
                (np.sin(k*distance), 1-np.cos(k*distance)))/k
            centres = world_points(path, yaw, [pose["x"], pose["y"]])
            gaps = []
            for p, heading in zip(centres, yaw+k*distance):
                envelope = world_points(corners, heading, p)
                separation = np.maximum(np.maximum(lo-envelope.max(axis=1), envelope.min(axis=1)-hi), 0.)
                gaps.append(float(np.linalg.norm(separation, axis=-1).min()))
            error = (distance[1]-distance[0])*(1+abs(k)*radius)/2
            scans = [swept_sector(scan, tf, .01, k, now=scan["arrived"], clock_ns=scan["clock_ns"],
                                  gazebo_no_return=True) for scan in load(directory/"scans.json")]
            report.append(dict(case=case, robot_xy_yaw=[pose["x"], pose["y"], yaw], curvature_m_inv=k,
                               travel_m=travel, sampled_aabb_gap_m=min(gaps), sampling_allowance_m=error,
                               nominal_xy_gap_lower_m=max(0., min(gaps)-error),
                               reasons=dict(Counter(r["reason"] for r in scans)),
                               rays=[r["sector_rays"] for r in scans if "sector_rays" in r]))
    previous = load(ROOT/"evidence/autorace_curve_calibration/lidar_replay.json")
    volumes = {Path(row["source"]).parent.name: dict(Counter(r["decisions"]["straight"]["experimental"] for r in row["rows"]))
               for row in previous["samples"] if "/lidar_fixture/" in row["source"]}
    payload = dict(light_collision_pose=light, light_collision_size_m=size, nominal_straight=approach,
                   cases=report, archived_real_volumes=volumes, motion_authorized=False)
    (OUT/"approach.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
