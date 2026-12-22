#!/usr/bin/env python3
"""Additional real renders: simultaneous objects and physical occlusion.

All changes are test instances on the private master; no image pixels are added.
"""
import json
import math
import time
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import rospy
from cv_bridge import CvBridge
from gazebo_msgs.srv import SpawnModel, DeleteModel, GetWorldProperties
from geometry_msgs.msg import Pose
from sensor_msgs.msg import Image
from tf.transformations import euler_matrix, quaternion_from_euler
from capture_objects import ROOT, BASE, OUT, matrix


def main():
    rospy.init_node('objects_extra_fixture', anonymous=True)
    assert ':11719/' in rospy.get_master().getUri()[2]
    world = rospy.ServiceProxy('/gazebo/get_world_properties', GetWorldProperties)
    assert 'autorace' not in world().model_names
    spawn = rospy.ServiceProxy('/gazebo/spawn_sdf_model', SpawnModel)
    delete = rospy.ServiceProxy('/gazebo/delete_model', DeleteModel)
    owned = []
    frames = []
    rospy.Subscriber('/camera/image', Image, lambda msg: frames.append(msg) if len(frames)<15 else frames.__setitem__(slice(None), [msg]), queue_size=1)
    bridge = CvBridge()
    records = []

    def original(name, model, centre, rpy):
        tree = ET.parse(str(BASE/model/'model.sdf')).getroot()
        node = tree.find('model')
        outer = node.find('pose')
        if outer is not None: outer.text = '0 0 0 0 0 0'
        local = matrix(node.find('link')) @ matrix(node.find('link/visual'))
        rotation = euler_matrix(*rpy)[:3, :3]
        translation = np.array(centre)-rotation @ local[:3, 3]
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = translation
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = quaternion_from_euler(*rpy)
        result = spawn(name, ET.tostring(tree, encoding='unicode'), '', pose, 'world')
        assert result.success, result.status_message
        owned.append(name)

    def occluder(name, centre, size, colour):
        xml = '<sdf version="1.6"><model name="occluder"><static>true</static><link name="screen"><visual name="screen"><geometry><box><size>{}</size></box></geometry><material><ambient>{}</ambient><diffuse>{}</diffuse></material></visual></link></model></sdf>'.format(' '.join(map(str, size)), colour, colour)
        pose = Pose(); pose.orientation.w = 1
        pose.position.x, pose.position.y, pose.position.z = centre
        result = spawn(name, xml, '', pose, 'world')
        assert result.success, result.status_message
        owned.append(name)

    def capture(name, expected):
        minimum = rospy.Time.now().to_sec()+.8
        frames.clear()
        deadline = time.monotonic()+30
        while (len(frames)<4 or frames[-4].header.stamp.to_sec()<minimum) and time.monotonic()<deadline:
            time.sleep(.05)
        assert len(frames)>=4 and frames[-4].header.stamp.to_sec()>=minimum
        for repeat, msg in enumerate(frames[-3:]):
            filename = '{}_{}.png'.format(name, repeat)
            cv2.imwrite(str(OUT/filename), bridge.imgmsg_to_cv2(msg, 'bgr8'))
            records.append(dict(file=filename, stamp_ns=msg.header.stamp.to_nsec(), expected=expected,
                test_scene='isolated_original_models_physical_occlusion', source='/camera/image'))
        print(name, flush=True)

    def clear():
        for name in owned: delete(name)
        owned.clear()

    try:
        original('objects_extra_stop_a', 'traffic_stop', [.55, -.18, .13], [0, 0, math.pi/2])
        original('objects_extra_stop_b', 'traffic_stop', [.55, .18, .13], [0, 0, math.pi/2])
        capture('multiple_stops', ['STOP', 'STOP'])
        clear()
        original('objects_extra_light', 'traffic_light_red', [.5, 0, .13], [0, 0, 0])
        occluder('objects_extra_lamp_cover', [.479, 0, .215], [.003, .105, .065], '0 0 0 1')
        capture('light_hidden_signal', ['TRAFFIC_LIGHT/unknown'])
        clear()
        original('objects_extra_stop_partial', 'traffic_stop', [.5, 0, .13], [0, 0, math.pi/2])
        occluder('objects_extra_sign_cover', [.475, .038, .13], [.003, .07, .27], '.65 .65 .65 1')
        capture('stop_partial_occlusion', ['STOP/partially_occluded'])
        clear()
        original('objects_extra_bar_tilt', 'traffic_bar_up', [.5, 0, .28], [math.pi/4, 0, 0])
        capture('barrier_diagonal', ['BARRIER/unknown'])
        clear()
        original('objects_extra_bar_partial', 'traffic_bar_up', [.5, 0, .28], [0, 0, 0])
        occluder('objects_extra_bar_cover', [.479, .09, .28], [.003, .15, .08], '.65 .65 .65 1')
        capture('barrier_partial_occlusion', ['BARRIER/partially_occluded'])
        clear()
    finally:
        clear()
        (OUT/'extra_manifest.json').write_text(json.dumps(records, indent=2)+'\n')


if __name__ == '__main__': main()
