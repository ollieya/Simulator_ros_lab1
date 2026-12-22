#!/usr/bin/env python3
"""Real Gazebo renders on the private fixture master. Never controls a robot.

Only test-created objects are spawned/deleted. Original SDF and textures are not
written. Ground-truth poses here are evaluation labels, never detector inputs.
"""
import argparse
import hashlib
import json
import math
import pathlib
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import rospy
from cv_bridge import CvBridge
from gazebo_msgs.srv import SpawnModel, DeleteModel, GetWorldProperties, GetModelState
from geometry_msgs.msg import Pose
from sensor_msgs.msg import Image, CameraInfo
from tf.transformations import euler_matrix, quaternion_from_euler, quaternion_matrix

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = ROOT/'catkin_ws/src/turtlebot3_simulations/turtlebot3_gazebo/models/turtlebot3_autorace_2020'
OUT = ROOT/'evidence/objects'


def matrix(element):
    values = [float(v) for v in element.findtext('pose', '0 0 0 0 0 0').split()]
    transform = euler_matrix(*values[3:])
    transform[:3, 3] = values[:3]
    return transform


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    assert rospy.get_master().getUri()[2].endswith(':11719/'), 'Private master required'
    rospy.init_node('objects_fixture_capture', anonymous=True)
    rospy.wait_for_service('/gazebo/spawn_sdf_model', timeout=80)
    spawn = rospy.ServiceProxy('/gazebo/spawn_sdf_model', SpawnModel)
    delete = rospy.ServiceProxy('/gazebo/delete_model', DeleteModel)
    world = rospy.ServiceProxy('/gazebo/get_world_properties', GetWorldProperties)
    model_state = rospy.ServiceProxy('/gazebo/get_model_state', GetModelState)
    assert 'autorace' not in world().model_names, 'Robot must not be in fixture'
    bridge = CvBridge()
    records = []
    frames = []
    rospy.Subscriber('/camera/image', Image, lambda msg: frames.append(msg) if len(frames) < 12 else frames.__setitem__(slice(None), [msg]), queue_size=1)
    info = rospy.wait_for_message('/camera/camera_info', CameraInfo, timeout=80)
    (OUT/'fixture_camera_info.json').write_text(json.dumps({'K': list(info.K), 'size': [info.width, info.height], 'frame': info.header.frame_id}, indent=2))
    items = [('traffic_stop', 'STOP'), ('traffic_parking', 'PARKING'), ('traffic_tunnel', 'TUNNEL'),
             ('traffic_light_red', 'TRAFFIC_LIGHT'), ('traffic_light_yellow', 'TRAFFIC_LIGHT'),
             ('traffic_light_green', 'TRAFFIC_LIGHT'), ('traffic_bar_down', 'BARRIER'), ('traffic_bar_up', 'BARRIER'),
             ('traffic_noentry', 'negative'), ('traffic_construction', 'negative'), ('traffic_left', 'negative')]
    poses = [(.5, 0, 0), (.75, .18, 0), (1.0, -.3, .4), (.6, -.25, -.4)] if not args.quick else [(.6, 0, 0)]
    current_name = None
    for name in world().model_names:
        if name == 'objects_fixture_item' or name.startswith('objects_fixture_capture_'):
            delete(name)
    try:
        for model, category in items:
            path = BASE/model/'model.sdf'
            xml = path.read_text()
            tree = ET.fromstring(xml).find('model')
            # Normalise only the placement in the in-memory TEST INSTANCE. Some
            # originals contain an outer world pose, composed by spawn_sdf_model.
            outer = tree.find('pose')
            if outer is not None:
                outer.text = '0 0 0 0 0 0'
            spawn_xml = ET.tostring(tree, encoding='unicode')
            spawn_xml = '<sdf version="1.6">'+spawn_xml+'</sdf>'
            # Spawn API supplies the outer pose; retain all original link/visual poses.
            link = tree.find('link')
            local = matrix(link) @ matrix(link.find('visual'))
            for index, (x, y, oblique) in enumerate(poses):
                outer_yaw = math.pi/2+oblique-(math.pi/2 if category in ('TRAFFIC_LIGHT', 'BARRIER') else 0)
                rotation = euler_matrix(0, 0, outer_yaw)[:3, :3]
                # Signs/light centre at road height .13; original bar visual at .35/.15.
                z = .28 if category == 'BARRIER' else .13
                centre = np.array([x, y, z])
                translation = centre-rotation @ local[:3, 3]
                pose = Pose()
                pose.position.x, pose.position.y, pose.position.z = translation
                pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = quaternion_from_euler(0, 0, outer_yaw)
                if current_name is not None:
                    delete(current_name)
                current_name = 'objects_fixture_capture_{}_{}'.format(model, index)
                result = spawn(current_name, spawn_xml, '', pose, 'world')
                assert result.success, result.status_message
                actual = model_state(current_name, 'world').pose
                q = actual.orientation
                actual_rotation = quaternion_matrix([q.x, q.y, q.z, q.w])[:3, :3]
                actual_centre = np.array([actual.position.x, actual.position.y, actual.position.z])+actual_rotation @ local[:3, 3]
                assert np.linalg.norm(actual_centre-centre) < .002, 'Fixture placement disagreement'
                # Gazebo transport removal/visual creation is asynchronous.
                # Unique names avoid renderer cache reuse; discard >0.7 sim s.
                minimum_stamp = rospy.Time.now().to_sec()+.7
                frames.clear()
                deadline = time.monotonic()+25
                while (len(frames) < 4 or frames[-4].header.stamp.to_sec() < minimum_stamp) and time.monotonic() < deadline:
                    time.sleep(.05)
                assert len(frames) >= 4 and frames[-4].header.stamp.to_sec() >= minimum_stamp, 'No current camera frames'
                name = '{}_{:02d}'.format(model, index)
                for repeat, msg in enumerate(frames[-3:]):
                    filename = '{}_{}.png'.format(name, repeat)
                    cv2.imwrite(str(OUT/filename), bridge.imgmsg_to_cv2(msg, 'bgr8'))
                    records.append({'file': filename, 'model': model, 'category': category,
                        'stamp_ns': msg.header.stamp.to_nsec(), 'centre_world': centre.tolist(),
                        'rotation_world': (rotation @ local[:3, :3]).tolist(),
                        'size_m': [float(v) for v in link.find('visual/geometry/box/size').text.split()],
                        'sdf_sha256': hashlib.sha256(xml.encode()).hexdigest(), 'oblique_rad': oblique,
                        'test_scene': 'isolated_original_models', 'source': '/camera/image'})
                print(name, flush=True)
        delete(current_name)
        current_name = None
        frames.clear()
        time.sleep(2)
        if frames:
            msg = frames[-1]
            cv2.imwrite(str(OUT/'empty_fixture.png'), bridge.imgmsg_to_cv2(msg, 'bgr8'))
            records.append({'file': 'empty_fixture.png', 'category': 'negative', 'stamp_ns': msg.header.stamp.to_nsec()})
    finally:
        if current_name is not None and current_name in world().model_names:
            delete(current_name)
        (OUT/'capture_manifest.json').write_text(json.dumps(records, indent=2)+'\n')


if __name__ == '__main__':
    main()
