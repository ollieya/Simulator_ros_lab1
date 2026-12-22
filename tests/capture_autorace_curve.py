"""Read-only stationary observations of the unmodified AutoRace world."""
import argparse
from collections import deque
import json
import math
import pathlib
import threading
import time

import cv2
import rospy
import rosgraph
from cv_bridge import CvBridge
from gazebo_msgs.srv import GetModelState
from geometry_msgs.msg import Twist
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState, LaserScan

from robot_panel.encoder_odometry import EncoderOdometry
from robot_panel.encoder_sync import EncoderSynchronizer
from robot_panel.lane_controller import LaneControllerConfig, lidar_corridor
from robot_panel.lane_detection import LaneDetector
from robot_panel.lidar_processing import decode_scan
from robot_panel.lidar_ros import LidarTf
from robot_panel.perspective_correction import PerspectiveCalibrations

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--output-root", type=pathlib.Path, default=ROOT / "evidence/autorace_curve")
    parser.add_argument("--expected", nargs=3, type=float, metavar=("X", "Y", "YAW"))
    parser.add_argument("--after-ns", type=int, default=0)
    parser.add_argument("--imu", action="store_true")
    parser.add_argument("--model", default="autorace")
    args = parser.parse_args()
    out = args.output_root / args.name
    if (out / "stationary.json").exists():
        raise RuntimeError("Observation already exists")
    out.mkdir(parents=True, exist_ok=True)
    rospy.init_node("autorace_curve_observer", anonymous=True)
    bridge = CvBridge()
    master = rosgraph.Master(rospy.get_name())

    def assert_no_drive():
        publishers = dict(master.getSystemState()[0]).get("/cmd_vel", [])
        if publishers:
            raise RuntimeError("Unexpected /cmd_vel publishers: " + str(publishers))

    assert_no_drive()
    topics = {"front": "/camera", "line": "/camera_line"}
    calibrations = PerspectiveCalibrations()
    infos = {}
    for camera, topic in topics.items():
        info = rospy.wait_for_message(topic + "/camera_info", CameraInfo, 30)
        calibrations.get(camera).check_info(info)
        infos[camera] = dict(frame=info.header.frame_id, K=list(info.K), D=list(info.D),
                             P=list(info.P), R=list(info.R), distortion_model=info.distortion_model,
                             size=[info.width, info.height], stamp_ns=info.header.stamp.to_nsec())
    capture = {camera: [] for camera in topics}
    scan = deque(maxlen=8)
    wheels = deque(maxlen=100)
    imu = deque(maxlen=512)
    lidar_tf = LidarTf()
    lock = threading.Lock()
    odometry = EncoderOdometry()
    encoder = EncoderSynchronizer(odometry)
    odom_poses = deque(maxlen=200)
    commands = []
    pose_service = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)
    truth = []
    last_sensor_stamp = {}

    def evaluate():
        model = pose_service(args.model, "world")
        if not model.success:
            raise RuntimeError(model.status_message)
        p, q, v = model.pose.position, model.pose.orientation, model.twist
        truth.append(dict(stamp_ns=rospy.Time.now().to_nsec(), x=p.x, y=p.y, z=p.z,
                          quaternion=[q.x, q.y, q.z, q.w],
                          speed_m_s=math.hypot(v.linear.x, v.linear.y), omega=v.angular.z))

    def on_wheels(msg):
        last_sensor_stamp["wheels"] = msg.header.stamp.to_nsec()
        if msg.header.stamp.to_nsec() < args.after_ns:
            return
        with lock:
            wheels.append(msg)
            odom_poses.extend(encoder.submit(msg.name, msg.position, msg.header.stamp.to_nsec(), time.monotonic()))

    def on_clock(msg):
        with lock:
            poses, reset = encoder.on_clock(msg.clock.to_nsec(), time.monotonic())
            if reset:
                odom_poses.clear()
            odom_poses.extend(poses)

    def on_command(msg):
        commands.append(dict(stamp_ns=rospy.Time.now().to_nsec(), v=msg.linear.x, omega=msg.angular.z,
                             nonzero=any((msg.linear.x, msg.linear.y, msg.linear.z,
                                          msg.angular.x, msg.angular.y, msg.angular.z))))

    def record(camera, msg):
        last_sensor_stamp[camera] = msg.header.stamp.to_nsec()
        if msg.header.stamp.to_nsec() < args.after_ns:
            return
        now, clock = time.monotonic(), rospy.Time.now().to_nsec()
        with lock:
            target = capture[camera]
            if len(target) < 8:
                target.append((msg, now, clock))

    subscribers = [rospy.Subscriber(topic + "/image", Image, lambda m, c=camera: record(c, m),
                                   queue_size=1, buff_size=2**23) for camera, topic in topics.items()]
    def on_scan(msg):
        last_sensor_stamp["scan"] = msg.header.stamp.to_nsec()
        if msg.header.stamp.to_nsec() >= args.after_ns:
            scan.append((msg, time.monotonic(), rospy.Time.now().to_nsec()))

    def on_imu(msg):
        stamp = msg.header.stamp.to_nsec()
        # Retain the whole short camera window, rather than only the latest
        # burst from the simulation's high-rate inertial plugin.
        if stamp >= args.after_ns and (not imu or stamp-imu[-1][0].header.stamp.to_nsec() >= 5000000):
            imu.append((msg, time.monotonic()))

    subscribers.append(rospy.Subscriber("/scan", LaserScan, on_scan, queue_size=1))
    subscribers.append(rospy.Subscriber("/joint_states", JointState, on_wheels, queue_size=20))
    subscribers.append(rospy.Subscriber("/clock", Clock, on_clock, queue_size=20))
    subscribers.append(rospy.Subscriber("/cmd_vel", Twist, on_command, queue_size=100))
    if args.imu:
        subscribers.append(rospy.Subscriber("/imu", Imu, on_imu, queue_size=20))
    evaluate()
    deadline = time.monotonic() + 20
    while not all(len(frames) >= 8 for frames in capture.values()) or len(scan) < 8 or len(wheels) < 5:
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Stationary sensor capture timed out: "
                               f"{[(key, len(rows)) for key, rows in capture.items()]}, scans={len(scan)}, "
                               f"wheels={len(wheels)}, imu={len(imu)}, gate={args.after_ns}, "
                               f"latest stamps={last_sensor_stamp}")
        assert_no_drive()
        evaluate()
        time.sleep(.2)
    with lock:
        now = time.monotonic()
        own_odom = dict(odometry=odometry.snapshot(now), sync=encoder.snapshot(now), poses=list(odom_poses))
    for subscriber in subscribers:
        subscriber.unregister()
    assert_no_drive()
    evaluate()
    if commands:
        raise RuntimeError("Unexpected command messages during read-only capture")
    detector = LaneDetector()
    end = truth[-1]
    if args.expected:
        x, y, yaw = args.expected
        for sample in truth:
            qx, qy, qz, qw = sample["quaternion"]
            angle = math.atan2(2*(qw*qz+qx*qy), 1-2*(qy*qy+qz*qz))-yaw
            if (math.hypot(sample["x"]-x, sample["y"]-y) > .002 or
                    abs(math.atan2(math.sin(angle), math.cos(angle))) > math.radians(.3)):
                raise RuntimeError("Read-only evaluator did not confirm the specified initial pose")
    data = {"read_only": True, "cmd_vel_publishers": [], "cameras": {},
            "camera_info": infos, "independent_trajectory": truth, "commands": commands,
            "own_odometry": own_odom,
            "evaluator_pose": dict(x=end["x"], y=end["y"], qz=end["quaternion"][2], qw=end["quaternion"][3]),
            "wheel_samples": len(wheels),
            "wheel_max_abs_velocity": max((abs(v) for m in wheels for v in m.velocity), default=None)}
    for camera, frames in capture.items():
        rows = []
        for i, (msg, arrived, clock) in enumerate(frames):
            rgb = bridge.imgmsg_to_cv2(msg, "rgb8")
            stamp = msg.header.stamp.to_nsec()
            if not cv2.imwrite(str(out / f"{camera}_{i:02}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise RuntimeError("Could not save camera image")
            rows.append(dict(stamp_ns=stamp, clock_ns=clock, arrived=arrived, ros_age_s=(clock-stamp)/1e9))
            if camera == "line":
                calibration = calibrations.get(camera)
                bev, valid = calibration.warp(rgb)
                rows[-1]["legacy_lane"] = detector.detect(bev, camera, "bev", valid, calibration.reference_x).result
        duration = (rows[-1]["stamp_ns"]-rows[0]["stamp_ns"])/1e9
        if duration <= 0 or len({r["stamp_ns"] for r in rows}) != len(rows):
            raise RuntimeError("Repeated camera timestamps")
        data["cameras"][camera] = dict(ros_fps=(len(rows)-1)/duration, samples=rows)
    msg, arrived, clock = scan[-1]
    decoded = decode_scan(msg, arrived)
    transform, tf_error = lidar_tf.lookup(decoded)
    camera_tf = {}
    for camera in topics:
        expected = calibrations.get(camera).tf
        tf = lidar_tf.buffer.lookup_transform(expected["parent"], expected["child"], rospy.Time(0)).transform
        t, r = tf.translation, tf.rotation
        translation, quaternion = [t.x, t.y, t.z], [r.x, r.y, r.z, r.w]
        same_rotation = abs(sum(a*b for a, b in zip(quaternion, expected["quaternion"]))) >= 1-1e-8
        if math.dist(translation, expected["translation"]) > 1e-6 or not same_rotation:
            raise RuntimeError(f"{camera} optical TF differs from calibration")
        camera_tf[camera] = dict(frame=expected["child"], translation=translation, quaternion=quaternion)
    lidar_tf.close()
    if transform is None:
        raise RuntimeError(tf_error)
    scan_data = dict(state="live", arrived=arrived, stamp_ns=decoded.stamp_ns,
                     safety_points=[transform.xy(distance*math.cos(angle), distance*math.sin(angle))
                                    for _, distance, angle in decoded.valid_rays])
    data["scan"] = dict(stamp_ns=decoded.stamp_ns, clock_ns=clock, frame=decoded.frame_id,
                        valid_rays=len(decoded.valid_rays), ros_age_s=(clock-decoded.stamp_ns)/1e9)
    data["lidar"] = lidar_corridor(scan_data, arrived, clock, 0., 0., LaneControllerConfig.load())
    data["camera_tf"] = camera_tf
    data["scan_tf"] = dict(translation=transform.translation, quaternion=transform.rotation)
    if args.imu:
        # IMU attitude is recorded as a measurement. Its relationship to the
        # road normal is evaluated separately before any use in projection.
        data["imu"] = [dict(stamp_ns=m.header.stamp.to_nsec(), arrived=arrived, frame=m.header.frame_id,
                            quaternion=[m.orientation.x, m.orientation.y, m.orientation.z, m.orientation.w],
                            acceleration=[m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z],
                            orientation_covariance=list(m.orientation_covariance))
                       for m, arrived in imu]
    # Preserve distinct non-finite values in strict JSON instead of losing
    # no-return and too-close observations when serializing the raw message.
    raw_scans = [dict(stamp_ns=s.header.stamp.to_nsec(), arrived=a, clock_ns=c, frame=s.header.frame_id,
                      angle_min=s.angle_min, angle_max=s.angle_max, angle_increment=s.angle_increment,
                      time_increment=s.time_increment, scan_time=s.scan_time,
                      range_min=s.range_min, range_max=s.range_max,
                      ranges=[v if math.isfinite(v) else str(v) for v in s.ranges],
                      intensities=[v if math.isfinite(v) else str(v) for v in s.intensities])
                 for s, a, c in scan]
    for name, result in (("scans", raw_scans), ("twist", commands), ("stationary", data)):
        (out / f"{name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print({camera: values["ros_fps"] for camera, values in data["cameras"].items()}, data["lidar"])


if __name__ == "__main__":
    main()
