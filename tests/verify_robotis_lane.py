"""Bounded physical test of the unmodified ROBOTIS PD callback.

The stock 1000-pixel center contract is fed by this robot's calibrated lower
camera. The callback's Twist is an intent. The sole actuating publisher is
the project's CommandPump, with an independent stop gate.
"""
import argparse
import json
import math
from pathlib import Path
import runpy
import time
from types import SimpleNamespace

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
import rospy
import rosgraph
from sensor_msgs.msg import CameraInfo, Image, JointState, LaserScan
import tf2_ros

from robot_panel.command_pump import CommandPump
from robot_panel.control import ControlConfig, ManualControl
from robot_panel.encoder_odometry import EncoderOdometry
from robot_panel.lane_controller import LaneControllerConfig, lidar_corridor
from robot_panel.lane_detection import LaneDetector
from robot_panel.lidar_processing import RigidTransform, decode_scan
from robot_panel.perspective_correction import PerspectiveCalibrations
from robot_panel.route_trial import visual_center


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    source = root/'catkin_ws/src/turtlebot3_autorace_2020/turtlebot3_autorace_driving/nodes/control_lane'
    controller_class = runpy.run_path(str(source), run_name='robotis_control_lane')['ControlLane']
    cv2.setNumThreads(1)
    rospy.init_node('robotis_lane_supervised_trial', anonymous=True)
    master = rosgraph.Master(rospy.get_name())
    if dict(master.getSystemState()[0]).get('/cmd_vel'):
        raise RuntimeError('Another command publisher is active')
    control, latest, odometry = ManualControl(ControlConfig()), {}, EncoderOdometry()
    control.set_mode('autonomous')
    config = LaneControllerConfig.load()
    calibration = PerspectiveCalibrations().get('line')
    detector, bridge = LaneDetector(), CvBridge()
    tf_buffer = tf2_ros.Buffer()
    listener = tf2_ros.TransformListener(tf_buffer)
    samples, commands = [], []
    vendor = controller_class.__new__(controller_class)
    vendor.MAX_VEL, vendor.lastError = .014, 0
    vendor.pub_cmd_vel = SimpleNamespace(publish=lambda msg: latest.update(intent=msg))

    def joints(msg):
        odometry.update(msg.name, msg.position, msg.header.stamp.to_nsec(), time.monotonic())

    def gate(connections):
        now = time.monotonic()
        ready = connections and now-latest.get('gate', 0.) <= .24
        return bool(ready), 'isolated supervisor freshness'

    def save(msg):
        commands.append(dict(wall=time.monotonic(), v=msg.linear.x, omega=msg.angular.z))

    subscribers = [rospy.Subscriber('/joint_states', JointState, joints, queue_size=30),
                   rospy.Subscriber('/cmd_vel', Twist, save, queue_size=100)]
    for topic, kind, key in (('/camera_line/image', Image, 'image'), ('/camera_line/camera_info', CameraInfo, 'info'),
                             ('/scan', LaserScan, 'scan')):
        subscribers.append(rospy.Subscriber(topic, kind, lambda msg,k: latest.update({k:(msg,time.monotonic())}),
                                            callback_args=key, queue_size=1, buff_size=2**21))
    pump = CommandPump(control, gate)
    pump.start()
    ready_frames, last, active, reason = 0, None, None, 'wall timeout'
    begin = time.monotonic()
    poses = []
    try:
        while not rospy.is_shutdown() and time.monotonic()-begin < 50:
            now, clock = time.monotonic(), rospy.Time.now().to_nsec()
            wheel = odometry.snapshot(now)
            if active is not None:
                poses.append(wheel)
                if now-latest.get('gate', 0.) > .24:
                    reason = 'command lease expired'; break
                if wheel['path_m']-active[1] >= .095 or clock-active[0] >= 14000000000:
                    reason = 'bounded end'; break
            if (wheel['state'] != 'active' or not all(k in latest for k in ('image', 'scan', 'info'))):
                if active is not None:
                    reason = 'missing wheel or sensor'; break
                time.sleep(.025); continue
            (image, arrival), (scan_msg, scan_arrival) = latest['image'], latest['scan']
            stamp = image.header.stamp.to_nsec()
            if not (0 <= now-arrival <= .6 and -200000000 <= clock-stamp <= 600000000):
                if active is not None:
                    reason = 'stale lane'; break
                time.sleep(.025); continue
            if stamp == last:
                time.sleep(.025); continue
            try:
                item = tf_buffer.lookup_transform('base_footprint', 'base_scan', rospy.Time(0), rospy.Duration(0)).transform
                t, q = item.translation, item.rotation
                tf = RigidTransform((t.x,t.y,t.z), (q.x,q.y,q.z,q.w))
                scan = decode_scan(scan_msg, scan_arrival)
                calibration.check_info(latest['info'][0])
            except (tf2_ros.TransformException, ValueError):
                if active is not None:
                    reason = 'calibration or scan TF'; break
                time.sleep(.025); continue
            last = stamp
            bev, valid = calibration.warp(bridge.imgmsg_to_cv2(image, 'rgb8'))
            lane = detector.detect(bev, 'line', 'bev', valid, calibration.reference_x).result
            offset, support = visual_center(lane, .252, calibration.ppm, calibration.reference_x, .65)
            if offset is None or abs(offset) > .045:
                ready_frames = 0
                if active is not None:
                    reason = 'lost verified lane'; break
                samples.append(dict(stamp=stamp, support=support, reason='lane not eligible'))
                continue
            center = 500-offset*320/.126
            vendor.cbFollowLane(SimpleNamespace(data=center))
            intent = latest['intent']
            v, omega = intent.linear.x, max(-.12, min(.12, intent.angular.z))
            lidar = lidar_corridor(dict(state='live', stamp_ns=scan.stamp_ns, arrived=scan.arrived,
                         safety_points=[tf.xy(r*math.cos(a),r*math.sin(a)) for _,r,a in scan.valid_rays]),
                         now, clock, v, omega, config)
            samples.append(dict(stamp=stamp, support=support, center=center, offset_m=offset,
                                raw=[intent.linear.x,intent.angular.z], bounded=[v,omega], lidar=lidar))
            if not lidar['clear']:
                ready_frames = 0
                if active is not None:
                    reason = lidar['reason']; break
                continue
            publishers = dict(master.getSystemState()[0]).get('/cmd_vel', [])
            if publishers != [rospy.get_name()]:
                reason = 'publisher conflict'; break
            latest['gate'] = now
            ready_frames += 1
            if ready_frames >= 3 and control.ready:
                if active is None:
                    active = (clock, wheel['path_m'], now)
                    cv2.imwrite(str(args.output/'first-frame.png'), bridge.imgmsg_to_cv2(image,'bgr8'))
                control.set_automatic(v, omega, min(now+.23, arrival+.6, scan_arrival+.6, wheel['arrived']+.6))
    finally:
        stop_at = time.monotonic()
        control.emergency_stop()
        pump.stop()
        pump.join(timeout=2)
        final = odometry.snapshot(time.monotonic())
        for sub in subscribers:
            sub.unregister()
        report = dict(reason=reason, start=active, stop_wall=stop_at, final=final, samples=samples, commands=commands, poses=poses,
                      wheel_path_m=final['path_m']-active[1] if active else 0., source=str(source.relative_to(root)),
                      publisher=rospy.get_name(), motion=any(row['v']>0 for row in commands))
        (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print({key:report[key] for key in ('reason','wheel_path_m','motion')},flush=True)
    raise SystemExit(0 if report['motion'] and reason == 'bounded end' else 1)


if __name__ == '__main__':
    main()
