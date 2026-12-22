"""Independent read-only recorder, kept alive after the panel closes."""
import json
import math
import pathlib
import time
import rospy
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan

root = pathlib.Path(__file__).resolve().parent.parent
rospy.init_node("manual_control_test_monitor", anonymous=True)
report = {"poses": [], "commands": [], "scan_minima": []}
last_pose = 0


def pose(message):
    global last_pose
    now = time.monotonic()
    if now-last_pose < 0.05 or "autorace" not in message.name:
        return
    last_pose = now
    index = message.name.index("autorace")
    p, q, v = message.pose[index].position, message.pose[index].orientation, message.twist[index]
    yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
    report["poses"].append({"wall": now, "x": p.x, "y": p.y, "yaw": yaw,
                             "v_world": math.hypot(v.linear.x, v.linear.y), "w": v.angular.z})


def command(message):
    report["commands"].append({"wall": time.monotonic(), "v": message.linear.x, "w": message.angular.z})


def scan(message):
    values = [r for r in message.ranges if math.isfinite(r) and r >= message.range_min]
    if values:
        report["scan_minima"].append({"wall": time.monotonic(), "range": min(values)})


rospy.Subscriber("/gazebo/model_states", ModelStates, pose, queue_size=1)
rospy.Subscriber("/cmd_vel", Twist, command, queue_size=20)
rospy.Subscriber("/scan", LaserScan, scan, queue_size=1)
from evidence_paths import evidence_dir
rospy.on_shutdown(lambda: (evidence_dir(root,'panel')/'manual_monitor.json').write_text(json.dumps(report, indent=2)))
rospy.spin()
