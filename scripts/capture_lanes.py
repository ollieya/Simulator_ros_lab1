#!/usr/bin/env python3
"""Capture distinct, current images read-only. No velocity publisher or model APIs."""
import argparse
import datetime
import json
import pathlib
import threading
import time

import cv2
import rospy
from cv_bridge import CvBridge
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image

parser = argparse.ArgumentParser()
parser.add_argument("--directory", default="evidence/lanes")
parser.add_argument("--samples", type=int, default=5)
args = parser.parse_args()
if not 1 <= args.samples <= 20:
    raise ValueError("samples must be 1…20")
root = pathlib.Path(__file__).resolve().parents[1]
directory = root/args.directory
directory.mkdir(parents=True, exist_ok=True)
rospy.init_node("lane_capture", anonymous=True)
baseline = rospy.wait_for_message("/clock", Clock, timeout=20).clock.to_nsec()
lock = threading.Lock()
latest = {}


def receive(message, key):
    with lock:
        latest[key] = message


subscribers = [rospy.Subscriber(topic, Image, receive, callback_args=key, queue_size=1, buff_size=2**23)
               for key, topic in (("front", "/camera/image"), ("line", "/camera_line/image"))]
report = {"captured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
          "baseline_clock_ns": baseline, "method": "Read-only; distinct timestamps at one stationary pose", "cameras": {"front": [], "line": []}}
last = {"front": baseline, "line": baseline}
bridge = CvBridge()
deadline = time.monotonic()+60
while time.monotonic() < deadline and any(len(frames) < args.samples for frames in report["cameras"].values()):
    with lock:
        raw = dict(latest)
    for key, message in raw.items():
        if len(report["cameras"][key]) >= args.samples or message.header.stamp.to_nsec() <= last[key]:
            continue
        last[key] = message.header.stamp.to_nsec()
        filename = "{}_raw_{}.png".format(key, len(report["cameras"][key]))
        assert cv2.imwrite(str(directory/filename), bridge.imgmsg_to_cv2(message, "bgr8"))
        report["cameras"][key].append({"file": filename, "stamp_ns": last[key],
                                        "width": message.width, "height": message.height})
    time.sleep(.35)
for subscriber in subscribers:
    subscriber.unregister()
assert all(len(frames) == args.samples for frames in report["cameras"].values()), "Camera capture timeout"
(directory/"capture.json").write_text(json.dumps(report, indent=2)+"\n")
print(json.dumps(report, indent=2))
