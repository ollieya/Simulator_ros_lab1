#!/usr/bin/env python3
"""Read-only fixture frame check. No publishers or drive actions."""
import json
import pathlib
import sys
import cv2
import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import CameraInfo,Image
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'apps'))
from robot_panel.lane_detection import LaneDetector,draw_lane_overlay
from robot_panel.perspective_correction import PerspectiveCalibrations
rospy.init_node('navigation_frame_probe',anonymous=True)
OUT=ROOT/'evidence/navigation/fixture_probe';OUT.mkdir(parents=True,exist_ok=True)
bridge=CvBridge();calibrations=PerspectiveCalibrations();detector=LaneDetector()
report={}
cv2.setNumThreads(1)
for key,topic in (('line','/camera_line'),('front','/camera')):
    info=rospy.wait_for_message(topic+'/camera_info',CameraInfo,timeout=20)
    message=rospy.wait_for_message(topic+'/image',Image,timeout=20)
    rgb=bridge.imgmsg_to_cv2(message,'rgb8');c=calibrations.get(key);c.check_info(info)
    bev,mask=c.warp(rgb);frame=detector.detect(bev,key,'bev',mask,c.reference_x)
    for name,image in (('raw',rgb),('bev',draw_lane_overlay(bev,frame))):
        cv2.imwrite(str(OUT/(key+'_'+name+'.png')),cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
    report[key]=dict(state=frame.result['state'],quality=frame.result['quality'],offset_px=frame.result['offset_px'],
        heading_deg=frame.result['direction_deg'],reason=frame.result['reason'],stamp=message.header.stamp.to_sec())
(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
