#!/usr/bin/env python3
"""Sample all stage 1 sensor streams simultaneously without moving the robot."""
import datetime
import json
import math
import pathlib
import subprocess
import threading
import time
import xml.etree.ElementTree as ET

import cv2
import rospy
from cv_bridge import CvBridge
from gazebo_msgs.srv import GetJointProperties, GetModelProperties, GetModelState, GetWorldProperties
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, JointState, LaserScan

root = pathlib.Path(__file__).resolve().parent.parent
rospy.init_node("lab1_readonly_verification", anonymous=True)
rospy.wait_for_service("/gazebo/get_world_properties", timeout=30)
report = {"checked_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
world_service = rospy.ServiceProxy("/gazebo/get_world_properties", GetWorldProperties)
model_service = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)
world = world_service()
robot = rospy.ServiceProxy("/gazebo/get_model_properties", GetModelProperties)("autorace")
before = model_service("autorace", "world")
report["world"] = {"success": world.success, "models": world.model_names,
                   "sim_time": world.sim_time, "rendering_enabled": world.rendering_enabled}
report["robot"] = {"success": robot.success, "body_names": robot.body_names,
                   "joint_names": robot.joint_names, "is_static": robot.is_static}
report["nodes"] = subprocess.check_output(["rosnode", "list"], text=True).splitlines()
report["topics"] = dict(rospy.get_published_topics())
specs = {"/scan": LaserScan, "/odom": Odometry, "/joint_states": JointState,
         "/camera/image": Image, "/camera_line/image": Image,
         "/simulation/ground_truth": Odometry,
         "/camera/camera_info": CameraInfo, "/camera_line/camera_info": CameraInfo}
baseline = rospy.wait_for_message("/clock", Clock, timeout=20).clock.to_sec()
streams = {topic: {"samples": [], "last": None} for topic in specs}
lock = threading.Lock()


def receive(message, topic):
    stamp = message.header.stamp.to_sec()
    if stamp <= baseline:  # Discard latched frames from an earlier subscription.
        return
    with lock:
        stream = streams[topic]
        if not stream["samples"] or stamp > stream["samples"][-1][0]:
            stream["samples"].append((stamp, time.monotonic()))
            stream["last"] = message


subscribers = [rospy.Subscriber(t, cls, receive, callback_args=t, queue_size=3, buff_size=2**23)
               for t, cls in specs.items()]
deadline = time.monotonic() + 35
while time.monotonic() < deadline:
    with lock:
        ready = all(len(s["samples"]) >= 3 for s in streams.values())
    if ready:
        break
    time.sleep(0.05)
sample_wall_start = time.monotonic()
sample_sim_start = rospy.Time.now().to_sec()
with lock:
    for stream in streams.values():
        stream["samples"] = []
time.sleep(12)
sample_wall_end = time.monotonic()
sample_sim_end = rospy.Time.now().to_sec()
for subscriber in subscribers:
    subscriber.unregister()
report["sampling"] = {"wall_seconds": sample_wall_end-sample_wall_start,
                      "sim_seconds": sample_sim_end-sample_sim_start,
                      "real_time_factor": (sample_sim_end-sample_sim_start)/(sample_wall_end-sample_wall_start),
                      "sim_start": sample_sim_start, "sim_end": sample_sim_end,
                      "all_streams_warmed_up": ready}
report["messages"] = {}
bridge = CvBridge()
for topic, stream in streams.items():
    samples, message = stream["samples"], stream["last"]
    if len(samples) < 3 or message is None:
        report["messages"][topic] = {"received": False, "samples": len(samples)}
        continue
    summary = {"received": True, "type": message._type, "samples": len(samples),
               "stamp_first": samples[0][0], "stamp_last": samples[-1][0],
               "rate_sim_hz": (len(samples)-1)/(samples[-1][0]-samples[0][0]),
               "rate_wall_hz": (len(samples)-1)/(samples[-1][1]-samples[0][1]),
               "frame_id": message.header.frame_id}
    if isinstance(message, LaserScan):
        finite = [v for v in message.ranges if math.isfinite(v)]
        summary.update(samples_per_scan=len(message.ranges), range_min=message.range_min,
                       range_max=message.range_max, finite_ranges=len(finite),
                       example_ranges_m=finite[:8])
    elif isinstance(message, Odometry):
        p, q, v = message.pose.pose.position, message.pose.pose.orientation, message.twist.twist
        summary.update(position=[p.x,p.y,p.z], orientation=[q.x,q.y,q.z,q.w],
                       linear_velocity=[v.linear.x,v.linear.y,v.linear.z],
                       angular_velocity=[v.angular.x,v.angular.y,v.angular.z],
                       child_frame_id=message.child_frame_id)
    elif isinstance(message, JointState):
        summary.update(names=message.name, position_rad=message.position,
                       velocity_rad_s=message.velocity, effort=message.effort)
        summary["wheel_positions_present"] = all(
            name in message.name and len(message.position) > message.name.index(name)
            and math.isfinite(message.position[message.name.index(name)])
            for name in ("wheel_left_joint", "wheel_right_joint"))
    elif isinstance(message, Image):
        summary.update(width=message.width, height=message.height, encoding=message.encoding)
        filename = "line_camera.png" if topic == "/camera_line/image" else "front_camera.png"
        frame = bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
        summary["saved_frame"] = cv2.imwrite(str(root / "evidence" / filename), frame)
        summary["file"] = "evidence/" + filename
    elif isinstance(message, CameraInfo):
        summary.update(width=message.width, height=message.height, K=message.K,
                       D=message.D, distortion_model=message.distortion_model)
    report["messages"][topic] = summary

joint_service = rospy.ServiceProxy("/gazebo/get_joint_properties", GetJointProperties)
report["gazebo_joint_positions_rad"] = {}
for name in ("wheel_left_joint", "wheel_right_joint"):
    joint = joint_service("autorace::" + name)
    report["gazebo_joint_positions_rad"][name] = {"success": joint.success,
                                                 "position": joint.position, "rate": joint.rate}
after = model_service("autorace", "world")
a, b = before.pose.position, after.pose.position
report["robot_displacement_during_check_m"] = math.sqrt((a.x-b.x)**2+(a.y-b.y)**2+(a.z-b.z)**2)
description = ET.fromstring(rospy.get_param("/robot_description"))
report["sensors_in_robot_description"] = [dict(s.attrib) for s in description.findall(".//sensor")]
report["odometry_source"] = [e.text for e in description.findall(".//odometrySource")]
report["camera_line_mount"] = description.find("joint[@name='camera_line_mount_joint']/origin").attrib
report["drive_plugin_count"] = len(description.findall(".//plugin[@filename='libgazebo_ros_diff_drive.so']"))
ogre = pathlib.Path.home() / ".gazebo/ogre.log"
if ogre.exists():
    report["graphics_renderer"] = [s for s in ogre.read_text(errors="replace").splitlines() if "GL_RENDERER =" in s]
windows = subprocess.run(["xwininfo", "-root", "-tree"], capture_output=True, text=True, timeout=10)
(root / "evidence/x11_windows.txt").write_text(windows.stdout + windows.stderr)
report["gazebo_gui_window_found"] = '"Gazebo"' in windows.stdout
report["mission_node_info"] = subprocess.run(["rosnode", "info", "/core_node_mission"],
    capture_output=True, text=True, timeout=10).stdout
report["cmd_vel_info"] = subprocess.run(["rostopic", "info", "/cmd_vel"],
    capture_output=True, text=True, timeout=10).stdout
checks = {"world_and_robot": world.success and robot.success,
          "clock_advances": sample_sim_end > sample_sim_start,
          "all_streams": all(s["received"] for s in report["messages"].values()),
          "wheel_positions": report["messages"]["/joint_states"].get("wheel_positions_present", False),
          "encoder_mode": report["odometry_source"] == ["encoder"],
          "single_drive_plugin": report["drive_plugin_count"] == 1,
          "both_cameras": sum(s["type"] in ("camera", "wideanglecamera")
                              for s in report["sensors_in_robot_description"]) == 2,
          "gui": report["gazebo_gui_window_found"],
          "robot_stationary": report["robot_displacement_during_check_m"] < 0.001,
          "official_mission_uses_world_position": "/simulation/ground_truth" in report["mission_node_info"],
          "no_motion_publishers": "Publishers: None" in report["cmd_vel_info"]}
report["checks"] = checks
report["success"] = all(checks.values())
(root / "evidence/runtime.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
print(json.dumps(report, indent=2, ensure_ascii=False))
assert report["success"], "Failed runtime checks: " + str([k for k,v in checks.items() if not v])
