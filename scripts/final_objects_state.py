#!/usr/bin/env python3
"""Read-only final safety/state evidence and separate main-scene error check."""
import datetime
import json
import math
import pathlib
import subprocess
import xml.etree.ElementTree as ET
import numpy as np
import rosgraph
import rospy
from gazebo_msgs.srv import GetModelState
from tf.transformations import euler_matrix, euler_from_quaternion, quaternion_matrix

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT/'evidence/objects'
rospy.init_node('objects_final_state', anonymous=True)
state = rospy.ServiceProxy('/gazebo/get_model_state', GetModelState)
robot = state('autorace', 'world')
assert robot.success
pubs = rosgraph.Master(rospy.get_name()).getSystemState()[0]
publishers = [node for topic, nodes in pubs if topic == '/cmd_vel' for node in nodes]
q = robot.pose.orientation
yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])[2]
p = robot.pose.position
speed = [robot.twist.linear.x, robot.twist.linear.y, robot.twist.angular.z]
processes = subprocess.check_output(['ps', '-eo', 'args='], text=True).splitlines()
report = dict(checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    robot_pose=[p.x, p.y, p.z, yaw], robot_velocity=speed, cmd_vel_publishers=publishers,
    main_simulation_running=any('/opt/ros/noetic/bin/roslaunch ' in line and '/launch/autorace_stage1.launch' in line for line in processes),
    fixture_running=any('/opt/ros/noetic/bin/roslaunch launch/objects_test.launch' in line for line in processes),
    panel_running=any('python3 -m robot_panel' in line or 'python3 -u tests/verify_objects_live.py' in line or 'python3 -u tests/verify_panel_live.py' in line for line in processes))
report['robot_stopped'] = all(abs(v) < 1e-4 for v in speed)
report['safe_final_state'] = report['robot_stopped'] and not publishers and not report['fixture_running'] and not report['panel_running'] and report['main_simulation_running']
live = json.loads((OUT/'live.json').read_text())
observation = next(obj for obj in live['main_observation']['objects'] if obj['type'] == 'TRAFFIC_LIGHT')
name = 'traffic_light_'+observation['state']
light = state(name, 'world')
if light.success:
    base = ROOT/'catkin_ws/src/turtlebot3_simulations/turtlebot3_gazebo/models/turtlebot3_autorace_2020'
    node = ET.parse(str(base/name/'model.sdf')).find('model/link/visual')
    pose = [float(v) for v in node.findtext('pose').split()]
    visual = euler_matrix(*pose[3:]); visual[:3, 3] = pose[:3]
    q = light.pose.orientation
    world = quaternion_matrix([q.x, q.y, q.z, q.w])
    world[:3, 3] = [light.pose.position.x, light.pose.position.y, light.pose.position.z]
    visual = world @ visual
    target = visual[:3, 3]
    normal = visual[:3, 1]
    side = -1 if np.dot(normal[:2], target[:2]-np.array([p.x, p.y])) > 0 else 1
    target = target+side*.0125*normal
    dx, dy = target[0]-p.x, target[1]-p.y
    angle = math.degrees(math.atan2(dy, dx)-yaw)
    distance = math.hypot(dx, dy)
    report['main_control'] = dict(type='TRAFFIC_LIGHT', state=observation['state'],
        estimated_angle_deg=observation['bearing_deg'], reference_angle_deg=angle,
        angle_error_deg=observation['bearing_deg']-angle,
        estimated_distance_m=observation['distance_m'], reference_distance_m=distance,
        distance_error_m=observation['distance_m']-distance,
        method='Separate get_model_state + original visual pose; stationary robot, after detector output',
        image_stamp_ns=observation['stamp_ns'])
(OUT/'final_state.json').write_text(json.dumps(report, indent=2)+'\n')
(OUT/'final_robot_state.txt').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report, indent=2))
assert report['safe_final_state']
