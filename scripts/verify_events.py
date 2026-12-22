#!/usr/bin/env python3
"""Exercise the official mission with an isolated position input; no robot motion.

Run only with mission_objects:=false. Creates the official environmental objects,
observes their actual Gazebo states, and removes only those test-created objects.
Never publishes /odom or /cmd_vel and never calls set_model_state.
"""
import datetime
import json
import math
import pathlib
import signal
import subprocess
import time

import rospy
from gazebo_msgs.srv import DeleteModel, GetModelState, GetWorldProperties
from nav_msgs.msg import Odometry

root = pathlib.Path(__file__).resolve().parent.parent
rospy.init_node("stage1_events_verification", anonymous=True)
rospy.wait_for_service("/gazebo/get_world_properties", timeout=30)
world = rospy.ServiceProxy("/gazebo/get_world_properties", GetWorldProperties)
state = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)
delete = rospy.ServiceProxy("/gazebo/delete_model", DeleteModel)
owned = {"traffic_left", "traffic_right", "down_bar", "up_bar", "praking_turtlebot3",
         "traffic_light_red", "traffic_light_yellow", "traffic_light_green"}
initial = world()
assert initial.success and not (set(initial.model_names) & owned), \
    "Run this test with mission_objects:=false in a fresh world"
before = state("autorace", "world")
assert before.success
report = {"checked_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
          "test_input_topic": "/stage1_test/mission_position", "events": [],
          "method": "Official node, isolated synthetic position input; real robot stationary"}
publisher = rospy.Publisher(report["test_input_topic"], Odometry, queue_size=1)
command = ["rosrun", "turtlebot3_autorace_core", "core_node_mission",
           "__name:=core_node_mission_event_test", "odom:=" + report["test_input_topic"]]
report["official_command"] = command
log = (root / "evidence/events_node.log").open("w")
process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
started = time.monotonic()
last = None


def observe():
    global last
    result = world()
    if not result.success:
        raise RuntimeError(result.status_message)
    visible = sorted(set(result.model_names) & owned)
    if visible != last:
        report["events"].append({"wall_elapsed_s": round(time.monotonic() - started, 3),
                                 "sim_time": result.sim_time, "objects": visible})
        last = visible
    return set(visible)


def wait_for(predicate, label, timeout=35):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not rospy.is_shutdown():
        objects = observe()
        if predicate(objects):
            report.setdefault("passed", []).append(label)
            return
        if process.poll() is not None:
            raise RuntimeError("Official mission exited before " + label)
        time.sleep(0.05)
    raise TimeoutError(label)


def send_position(x, y):
    message = Odometry()
    message.header.stamp = rospy.Time.now()
    message.header.frame_id = "world"
    message.child_frame_id = "test_position_only"
    message.pose.pose.position.x = x
    message.pose.pose.position.y = y
    message.pose.pose.orientation.w = 1
    publisher.publish(message)
    report.setdefault("synthetic_inputs", []).append({"x": x, "y": y,
        "topic": report["test_input_topic"], "wall_elapsed_s": round(time.monotonic() - started, 3)})


try:
    wait_for(lambda m: "traffic_light_red" in m, "red")
    wait_for(lambda m: "traffic_light_yellow" in m and "traffic_light_red" not in m, "yellow")
    wait_for(lambda m: "traffic_light_green" in m and "traffic_light_yellow" not in m, "green")
    wait_for(lambda m: "down_bar" in m and len(m & {"traffic_left", "traffic_right"}) == 1,
             "gate_initially_closed_and_mission_ready")
    assert publisher.get_num_connections() == 1, "Unexpected test input subscribers"
    report["test_input_connections"] = publisher.get_num_connections()
    # First coordinate meets only the opening condition, not the closing trigger.
    send_position(-1.50, 1.25)
    wait_for(lambda m: "up_bar" in m and "down_bar" not in m, "gate_opened")
    send_position(-1.30, 1.25)
    wait_for(lambda m: "down_bar" in m and "up_bar" not in m, "gate_closed_again")
    process.wait(timeout=10)
    report["official_exit_code"] = process.returncode
    assert process.returncode == 0
    after = state("autorace", "world")
    assert after.success
    a, b = before.pose.position, after.pose.position
    report["robot_position_before"] = [a.x, a.y, a.z]
    report["robot_position_after"] = [b.x, b.y, b.z]
    report["robot_displacement_m"] = math.sqrt((a.x-b.x)**2 + (a.y-b.y)**2 + (a.z-b.z)**2)
    assert report["robot_displacement_m"] < 0.001, "Robot unexpectedly moved"
    report["success"] = True
except Exception as error:
    report["success"] = False
    report["error"] = str(error)
    raise
finally:
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
        process.wait(timeout=10)
    for name in sorted(set(world().model_names) & owned):
        result = delete(name)
        if not result.success:
            report.setdefault("cleanup_errors", []).append(result.status_message)
    log.close()
    (root / "evidence/mission_events.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
