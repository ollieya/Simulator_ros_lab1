"""Isolated stationary spawns of the stock robot; no set-state or Twist."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import rospy
import rosgraph
from gazebo_msgs.srv import DeleteModel, GetWorldProperties, SpawnModel
from geometry_msgs.msg import Pose
from sensor_msgs.msg import JointState

from curve_camera_evidence import Course
from robot_panel.curve_safety import footprint_clearance


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence/autorace_curve_calibration"
VARIANTS = [("centre", 0, 0), ("left05", 5, 0), ("right05", -5, 0),
            ("left10", 10, 0), ("right10", -10, 0), ("yaw_p3", 0, 3), ("yaw_m3", 0, -3),
            ("yaw_p5", 0, 5), ("yaw_m5", 0, -5), ("left05_p3", 5, 3), ("left05_m3", 5, -3),
            ("right05_p3", -5, 3), ("right05_m3", -5, -3)]


def planned_cases(survey_stations=False):
    survey = json.loads((ROOT/"evidence/autorace_curve/course_geometry.json").read_text())
    safety = json.loads((ROOT/"evidence/autorace_curve_visibility/clearance.json").read_text())
    course = Course(survey)
    cases = []
    # Nearby solid scene objects, with circumscribed collision radii. The
    # remaining stock structures lie away from this corner of the plane.
    nearby = ((1.3, -1.95, .062), (1.95, -1., .062), (1.08, -.838, .062),
              (1.08, -.728, .062), (.95, -.758, .062))
    body_radius = max(math.hypot(x, y) for x0, y0, x1, y1 in safety["rectangles"].values()
                      for x in (x0, x1) for y in (y0, y1))
    stations = (("entry", 0.), ("middle", course.length/2), ("exit", course.length+.035))
    if survey_stations:
        stations = [("entry", 0.), *[(f"arc{angle}", course.length*angle/90) for angle in (15, 30, 45, 60, 75)],
                    ("exit", course.length+.035)]
    extra = ("left05_p3", "yaw_m5", "right05_m3", "left10", "yaw_p5", "right10", "yaw_m3")
    for index, (name, progress) in enumerate(stations):
        origin = course.points([progress])[0].mean(axis=0)
        theta = float(course.tangents(np.array([progress]))[0])
        for suffix, mm, degrees in VARIANTS:
            if survey_stations and suffix not in ("centre", extra[index]):
                continue
            x, y = origin + mm*.001*np.array([-math.sin(theta), math.cos(theta)])
            yaw = theta + math.radians(degrees)
            pose = [float(x), float(y), yaw]
            clear = footprint_clearance(safety["rectangles"], course.local([pose]), course.radius,
                                       safety["width_m"], safety["paint_half_allowance_m"], .004, 0.)
            obstacle_gap = min(math.hypot(x-a, y-b)-r-body_radius for a, b, r in nearby)
            cases.append(dict(name=name+"_"+suffix, position=name, lateral_mm=mm, yaw_error_deg=degrees,
                              progress_m=progress, pose=pose, paint_preflight_m=clear["usable_margin_m"],
                              obstacle_preflight_m=obstacle_gap,
                              eligible=clear["fits"] and obstacle_gap > .02, split="held_out"))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--output-root", type=Path, default=OUT)
    parser.add_argument("--survey-stations", action="store_true")
    args = parser.parse_args()
    out = args.output_root
    out.mkdir(parents=True, exist_ok=True)
    cases = planned_cases(args.survey_stations)
    (out/"cases.json").write_text(json.dumps(cases, indent=2)+"\n")
    if args.plan:
        print(f"{sum(c['eligible'] for c in cases)}/{len(cases)} preflight poses")
        return
    rospy.init_node("curve_isolated_spawns", anonymous=True)
    master = rosgraph.Master(rospy.get_name())
    for service in ("/gazebo/delete_model", "/gazebo/spawn_urdf_model", "/gazebo/get_world_properties"):
        rospy.wait_for_service(service, 20)
    delete = rospy.ServiceProxy("/gazebo/delete_model", DeleteModel)
    spawn = rospy.ServiceProxy("/gazebo/spawn_urdf_model", SpawnModel)
    world = rospy.ServiceProxy("/gazebo/get_world_properties", GetWorldProperties)
    robot = rospy.get_param("/robot_description")
    (out/"robot_description.urdf").write_text(robot)

    def check_no_drive():
        if dict(master.getSystemState()[0]).get("/cmd_vel"):
            raise RuntimeError("A command publisher is present")

    def remove_robot(model):
        if model in world().model_names:
            response = delete(model)
            if not response.success:
                raise RuntimeError(response.status_message)
        end = time.monotonic()+6
        while model in world().model_names:
            if time.monotonic() > end:
                raise RuntimeError("Previous robot still present")
            time.sleep(.05)

    check_no_drive()
    # Wait for the original delayed launch to finish, including its ROS
    # plugins, before replacing that single stationary robot.
    rospy.wait_for_message("/joint_states", JointState, 35)
    remove_robot("autorace")
    remaining = [case for case in cases if case["eligible"] and
                 not (out/"stations"/case["name"]/"stationary.json").exists()]
    batch = remaining[:args.batch]
    for index, case in enumerate(batch):
        path = out/"stations"/case["name"]
        path.mkdir(parents=True, exist_ok=True)
        if (path/"stationary.json").exists() or not case["eligible"]:
            print(case["name"], "existing or preflight denied", flush=True)
            continue
        check_no_drive()
        x, y, yaw = case["pose"]
        pose = Pose()
        pose.position.x, pose.position.y = x, y
        pose.orientation.z, pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
        model = "isolated_"+case["name"]
        response = spawn(model, robot, "/", pose, "world")
        if not response.success:
            raise RuntimeError(response.status_message)
        try:
            time.sleep(.65)
            wheel = rospy.wait_for_message("/joint_states", JointState, 6)
            stamp = wheel.header.stamp.to_nsec()
            if stamp <= 0:
                raise RuntimeError("No stamped wheel epoch after fresh spawn")
            command = [sys.executable, str(ROOT/"tests/capture_autorace_curve.py"), case["name"],
                       "--output-root", str(path.parent), "--after-ns", str(stamp), "--imu", "--model", model,
                       "--expected", *map(str, case["pose"])]
            with (path/"capture.log").open("a", encoding="utf-8") as log:
                print("Spawning observation", model, "wheel epoch", stamp, "clock",
                      rospy.Time.now().to_nsec(), file=log, flush=True)
                status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=55).returncode
            print(case["name"], status, flush=True)
            if status:
                raise RuntimeError(f"Capture failed; see {path/'capture.log'}")
        finally:
            if index+1 < len(batch):
                remove_robot(model)


if __name__ == "__main__":
    main()
