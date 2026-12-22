"""Stationary-only survey of the teaching world using the real ROS sensors."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import rospy
import rosgraph
import tf2_ros
from cv_bridge import CvBridge
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import DeleteModel, GetWorldProperties, SetModelState, SpawnModel
from geometry_msgs.msg import Pose
from sensor_msgs.msg import Image, LaserScan

from robot_panel.object_detection import ObjectDetector
from robot_panel.lidar_processing import RigidTransform, decode_scan
from robot_panel.lane_detection import LaneDetector
from robot_panel.perspective_correction import PerspectiveCalibrations


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--bay', type=int, choices=(1,2), default=1)
    p.add_argument('--parking-only', action='store_true')
    p.add_argument('--overview', action='store_true')
    args = p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    geo = json.loads(Path('config/lab1_teaching_track.json').read_text())
    cv2.setNumThreads(1)
    rospy.init_node('teaching_sensor_survey', anonymous=True)
    master = rosgraph.Master(rospy.get_name())
    rospy.wait_for_service('/gazebo/get_world_properties', 20)
    models = rospy.ServiceProxy('/gazebo/get_world_properties', GetWorldProperties)().model_names
    move = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)
    buffer = tf2_ros.Buffer(); listener = tf2_ros.TransformListener(buffer)
    bridge, detector = CvBridge(), ObjectDetector()
    calibration, lane_detector = PerspectiveCalibrations().get('line'), LaneDetector()
    latest = {}
    topics = (('front','/camera/image',Image), ('line','/camera_line/image',Image), ('scan','/scan',LaserScan))
    subscriptions = [rospy.Subscriber(topic, kind, lambda m,key: latest.update({key:m}), name, queue_size=1,
                                      buff_size=2**21) for name,topic,kind in topics]
    start = time.monotonic()
    while len(latest)<3 and time.monotonic()-start<18:
        time.sleep(.04)
    if len(latest)<3:
        raise RuntimeError('Missing real sensor streams')
    tf = buffer.lookup_transform('base_footprint','base_scan',rospy.Time(0),rospy.Duration(4)).transform
    t,q=tf.translation,tf.rotation
    rigid=RigidTransform((t.x,t.y,t.z),(q.x,q.y,q.z,q.w))
    result = dict(models=models, topics=[t[1] for t in topics], cases={})

    def stationary(pose):
        if dict(master.getSystemState()[0]).get('/cmd_vel'):
            raise RuntimeError('Survey requires zero command publishers')
        x,y,yaw = pose
        state = ModelState(model_name='autorace',reference_frame='world')
        state.pose.position.x,state.pose.position.y = x,y
        state.pose.orientation.z,state.pose.orientation.w = math.sin(yaw/2),math.cos(yaw/2)
        outcome=move(state)
        if not outcome.success:
            raise RuntimeError(outcome.status_message)
        rospy.sleep(.45)

    def observe(name, pose, seconds, setup=True):
        if setup:
            stationary(pose)
        clock_start = rospy.Time.now().to_sec()
        wall_start = time.monotonic()
        candidates, visual_only, scans, lanes = Counter(), Counter(), [], Counter()
        points = []
        previous = {}
        version = 0
        while rospy.Time.now().to_sec()-clock_start < seconds and time.monotonic()-wall_start < seconds*3+8:
            for key in ('front','line','scan'):
                msg=latest[key]; stamp=msg.header.stamp.to_nsec()
                if stamp == previous.get(key):
                    continue
                previous[key]=stamp
                if key == 'scan':
                    decoded=decode_scan(msg,time.monotonic())
                    points=[rigid.xy(r*math.cos(a),r*math.sin(a)) for _,r,a in decoded.valid_rays]
                    x,y,yaw=pose
                    world_points=[(x+u*math.cos(yaw)-v*math.sin(yaw),y+u*math.sin(yaw)+v*math.cos(yaw)) for u,v in points]
                    bays=[sum(abs(px-a)<.18 and abs(py-b)<.225 for px,py in world_points) for a,b in geo['occupied_bay_positions']]
                    scans.append(dict(stamp_ns=stamp,rays=len(points),bay_hits=bays,
                                      forward_hits=sum(.12<u<.70 and abs(v)<.13 for u,v in points),
                                      maze_cylinder_hits=sum(any(abs(math.hypot(px-a,py-b)-r)<.04 for a,b,r in geo['maze_cylinders']) for px,py in world_points),
                                      maze_wall_hits=sum(any(abs(px-a)<=w/2+.03 and abs(py-b)<=h/2+.03 for a,b,w,h in geo['maze_walls']) for px,py in world_points)))
                else:
                    rgb=bridge.imgmsg_to_cv2(msg,'rgb8')
                    raw=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
                    if key not in images:
                        cv2.imwrite(str(args.output/f'{name}_{key}.png'),raw)
                    images.add(key)
                    if key == 'front':
                        if name in ('start','stop_barrier'):
                            bucket = int((rospy.Time.now().to_sec()-clock_start)/3)
                            image = args.output/f'{name}_timeline_{bucket:02d}.png'
                            if not image.exists(): cv2.imwrite(str(image),raw)
                        version+=1
                        observed=detector.detect(rgb,stamp,time.monotonic(),version).result
                        for item in observed.get('objects',[]):
                            if item['validity']=='detected_position_unknown':
                                visual_only[item['type']+':'+item.get('state','')]+=1
                            if item['validity']=='detected':
                                k=item['type']+':'+item.get('state','')
                                candidates[k]+=1
                                image=args.output/f'{name}_{k.replace(":","_")}.png'
                                if not image.exists(): cv2.imwrite(str(image),raw)
                    else:
                        bev,valid=calibration.warp(rgb)
                        lane=lane_detector.detect(bev,'line','bev',valid,calibration.reference_x).result
                        lanes[lane['state']]+=1
            time.sleep(.035)
        result['cases'][name]=dict(pose=pose,objects=dict(candidates),visual_only=dict(visual_only),scans=scans,lanes=dict(lanes),stamps=previous)
        scan_image = np.full((400,400,3),245,np.uint8)
        for x,y in points:
            cv2.circle(scan_image,(round(200-y*70),round(200-x*70)),2,(46,82,120),-1)
        cv2.arrowedLine(scan_image,(200,203),(200,184),(35,35,220),2)
        cv2.imwrite(str(args.output/f'{name}_lidar.png'),scan_image)

    def case(name, pose, seconds, setup=True):
        images.clear()
        detector.reset()
        observe(name,pose,seconds,setup)
        (args.output/'survey.json').write_text(json.dumps(result,indent=2)+'\n')

    images=set()
    if not args.parking_only:
        case('start',(0.,-.02,0.),26,False)
    for i,y in enumerate((1.45,2.22),1):
        case(f'bay_{i}',(.86,y,math.pi/2),2.1)
    if args.parking_only:
        views = [(.86,y,math.pi/2) for y in (.62,.72,.82)] + [(.86,.91,1.03),(.937,.943,.97)]
        for i,pose in enumerate(views):
            case(f'parking_view_{i}',pose,2.1)
    if not args.parking_only:
        case('parking_sign',(.86,.91,math.pi/2),2.5)
        case('stop_barrier',(-1.65,4.2,math.pi),25)
        case('stop_sign',(-.99,4.2,math.pi),2.5)
        case('maze',(-2.94,0.,0.),2.2)
        case('maze_sign',(-4.4,1.04,-math.pi/2),2.2)
    if args.overview:
        stationary((0.,-.02,0.))
        save_overview(args.output/'gazebo-overview.png',bridge)
    print({k:v['objects'] for k,v in result['cases'].items()},flush=True)


def save_overview(path,bridge):
    sdf='''<sdf version="1.6"><model name="survey_overhead"><static>true</static><link name="camera">
    <sensor name="overview" type="camera"><always_on>true</always_on><update_rate>2</update_rate>
    <camera><horizontal_fov>1.04</horizontal_fov><image><width>900</width><height>750</height>
    <format>R8G8B8</format></image><clip><near>.1</near><far>20</far></clip></camera>
    <plugin name="teaching_survey_camera" filename="libgazebo_ros_camera.so">
    <cameraName>teaching_overview</cameraName><imageTopicName>image</imageTopicName>
    <frameName>teaching_overview</frameName></plugin></sensor></link></model></sdf>'''
    pose=Pose()
    pose.position.x,pose.position.y,pose.position.z=-1.9,2.04,8.1
    pose.orientation.y=pose.orientation.w=math.sqrt(.5)
    spawned=rospy.ServiceProxy('/gazebo/spawn_sdf_model',SpawnModel)('survey_overhead',sdf,'',pose,'world')
    if not spawned.success:
        raise RuntimeError(spawned.status_message)
    try:
        image=rospy.wait_for_message('/teaching_overview/image',Image,timeout=14)
        cv2.imwrite(str(path),bridge.imgmsg_to_cv2(image,'bgr8'))
    finally:
        rospy.ServiceProxy('/gazebo/delete_model',DeleteModel)('survey_overhead')


if __name__=='__main__':
    main()
