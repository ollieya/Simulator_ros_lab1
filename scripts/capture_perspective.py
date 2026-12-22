#!/usr/bin/env python3
"""Read-only capture of real images, CameraInfo, fixed TF and robot description."""
import json
import pathlib
import time
import datetime

import cv2
import rospy
import tf2_ros
from cv_bridge import CvBridge
from sensor_msgs.msg import CameraInfo, Image
from rosgraph_msgs.msg import Clock

root = pathlib.Path(__file__).resolve().parents[1]
directory = root / "evidence/perspective"
directory.mkdir(parents=True, exist_ok=True)
rospy.init_node("perspective_calibration_capture", anonymous=True)
buffer = tf2_ros.Buffer()
listener = tf2_ros.TransformListener(buffer)
bridge = CvBridge()
report = {"captured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "cameras": {}}
for key, topic, frame in (("front", "/camera", "camera_optical_frame"),
                          ("line", "/camera_line", "camera_line_optical_frame")):
    info = rospy.wait_for_message(topic+"/camera_info", CameraInfo, timeout=30)
    transform = buffer.lookup_transform("base_footprint", frame, rospy.Time(0), rospy.Duration(10))
    t, q = transform.transform.translation, transform.transform.rotation
    camera = {"topic": topic+"/image", "info_topic": topic+"/camera_info",
              "width": info.width, "height": info.height, "frame_id": info.header.frame_id,
              "distortion_model": info.distortion_model, "K": list(info.K), "D": list(info.D),
              "P": list(info.P), "R": list(info.R),
              "tf": {"parent": "base_footprint", "child": frame,
                     "translation": [t.x, t.y, t.z], "quaternion": [q.x, q.y, q.z, q.w]},
              "frames": []}
    last_stamp = rospy.wait_for_message("/clock", Clock, timeout=10).clock.to_nsec()
    for index in range(5):
        deadline = time.monotonic()+20
        while True:
            image = rospy.wait_for_message(topic+"/image", Image, timeout=15)
            if image.header.stamp.to_nsec() > last_stamp:
                break
            if time.monotonic() > deadline:
                raise RuntimeError("No new camera timestamp: "+topic)
            time.sleep(.1)
        last_stamp = image.header.stamp.to_nsec()
        path = directory / ("{}_raw_{}.png".format(key, index))
        assert cv2.imwrite(str(path), bridge.imgmsg_to_cv2(image, desired_encoding="bgr8"))
        camera["frames"].append({"file": path.name, "stamp_ns": image.header.stamp.to_nsec(),
                                 "frame_id": image.header.frame_id})
        time.sleep(.5)
    report["cameras"][key] = camera
(directory/"camera_parameters.json").write_text(json.dumps(report, indent=2)+"\n")
(directory/"robot_description.xml").write_text(rospy.get_param("/robot_description"))
listener.unregister()
print(json.dumps(report, indent=2))
