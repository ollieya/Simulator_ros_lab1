#!/usr/bin/env python3
"""Final read-only verification; never supplies state to the lane controller."""
import datetime
import argparse
import json
import pathlib
import subprocess
import rosgraph
import rospy
from gazebo_msgs.srv import GetModelState,GetWorldProperties

ROOT=pathlib.Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--output',type=pathlib.Path,default=ROOT/'evidence/navigation')
OUT=parser.parse_args().output;OUT.mkdir(parents=True,exist_ok=True)
rospy.init_node('navigation_final_verification',anonymous=True)
robot=rospy.ServiceProxy('/gazebo/get_model_state',GetModelState)('autorace','world')
world=rospy.ServiceProxy('/gazebo/get_world_properties',GetWorldProperties)()
assert robot.success and world.success
pubs=rosgraph.Master(rospy.get_name()).getSystemState()[0]
publishers=[node for topic,nodes in pubs if topic=='/cmd_vel' for node in nodes]
processes=subprocess.check_output(['ps','-eo','pid=,comm=,args='],text=True).splitlines()
servers=[];wrappers=[]
for line in processes:
    parts=line.split(None,2)
    if len(parts)<3 or parts[1]!='gzserver':continue
    executable=str(pathlib.Path('/proc')/parts[0]/'exe')
    try:executable=str(pathlib.Path(executable).resolve(strict=True))
    except OSError:continue
    item=dict(pid=int(parts[0]),executable=executable,args=parts[2])
    if pathlib.Path(executable).name.startswith('gzserver'):servers.append(item)
    else:wrappers.append(item)
panels=[];probes=[]
for line in processes:
    parts=line.split(None,2)
    if len(parts)<3:continue
    if parts[1] in ('python3','python') and (' -m robot_panel' in parts[2] or
            any(token in parts[2] for token in ('tests/verify_','tests/profile_navigation.py','tests/return_to_regression_straight.py','tests/localization_manual_return.py'))):panels.append(line)
    if parts[1] not in ('bash','sh') and any(token in parts[2] for token in ('/tmp/gazebo_camera_probe','tests/ros_camera_probe.py','tests/manual_monitor.py')):probes.append(line)
p,q=robot.pose.position,robot.pose.orientation
velocities=[robot.twist.linear.x,robot.twist.linear.y,robot.twist.angular.z]
report=dict(checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    robot_position=[p.x,p.y,p.z],robot_quaternion=[q.x,q.y,q.z,q.w],robot_velocity=velocities,
    cmd_vel_publishers=publishers,gazebo_server_count=len(servers),gazebo_servers=servers,gazebo_launch_wrappers=wrappers,panel_processes=panels,
    ordinary_world_running=any('turtlebot3_autorace_2020.world' in item['args'] for item in servers),
    fixture_running=any(any(path in line for path in ('/launch/lane_controller_test.launch','/launch/localization_test.launch')) and 'roslaunch' in line for line in processes),
    test_obstacle_remaining='navigation_test_obstacle' in world.model_names,measurement_processes=probes)
report['safe_final_state']=all(abs(v)<1e-4 for v in velocities) and not publishers and len(servers)==1 and not panels and not probes and report['ordinary_world_running'] and not report['fixture_running'] and not report['test_obstacle_remaining']
(OUT/'final_state.json').write_text(json.dumps(report,indent=2)+'\n')
(OUT/'final_robot_state.txt').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2));assert report['safe_final_state']
