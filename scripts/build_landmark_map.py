#!/usr/bin/env python3
"""Offline static SDF survey. Never reads a running robot or Gazebo service."""
import json,math,pathlib,xml.etree.ElementTree as ET
import numpy as np
import cv2
ROOT=pathlib.Path(__file__).resolve().parents[1]
WORLD=ROOT/'catkin_ws/src/turtlebot3_simulations/turtlebot3_gazebo/worlds/turtlebot3_autorace_2020.world'
MODELS=WORLD.parent.parent/'models/turtlebot3_autorace_2020'
def transform(text):
 v=list(map(float,(text or '0 0 0 0 0 0').split()));x,y,z,r,p,w=v
 cr,sr,cp,sp,cw,sw=math.cos(r),math.sin(r),math.cos(p),math.sin(p),math.cos(w),math.sin(w)
 m=np.eye(4);m[:3,:3]=[[cw*cp,cw*sp*sr-sw*cr,cw*sp*cr+sw*sr],[sw*cp,sw*sp*sr+cw*cr,sw*sp*cr-cw*sr],[-sp,cp*sr,cp*cr]];m[:3,3]=[x,y,z];return m
def build():
 landmarks=[];zones=[]
 for inc in ET.parse(str(WORLD)).getroot().find('world').findall('include'):
  model=inc.findtext('uri').split('/')[-1]
  if model not in ('traffic_stop','traffic_parking','traffic_tunnel'):continue
  category={'traffic_stop':'STOP','traffic_parking':'PARKING','traffic_tunnel':'TUNNEL'}[model]
  sdf=ET.parse(str(MODELS/model/'model.sdf')).getroot().find('model');link=sdf.find('link');visual=link.find('visual')
  # SDF 1.6 include/pose OVERRIDES the model root pose, not an extra transform.
  # Link and visual poses still compose. Important: tunnel has root z=.125.
  matrix=transform(inc.findtext('pose',sdf.findtext('pose')))@transform(link.findtext('pose'))@transform(visual.findtext('pose'))
  size=list(map(float,visual.findtext('geometry/box/size').split()));centre=matrix[:3,3]
  # The detector measures the centre of the colour silhouette on the broad
  # textured +/-Y faces. X/Y differs from model origin by the face half-depth.
  texture_name='tunnel' if category=='TUNNEL' else model
  texture_path=MODELS/model/'materials/textures'/(texture_name+'.png')
  texture=cv2.imread(str(texture_path));hsv=cv2.cvtColor(texture,cv2.COLOR_BGR2HSV)
  object_config=json.loads((ROOT/'config/object_detection.json').read_text());mask=np.zeros(texture.shape[:2],np.uint8)
  for lo,hi in object_config['hsv']['blue' if category=='PARKING' else 'red']:
   mask|=cv2.inRange(hsv,np.array(lo,np.uint8),np.array(hi,np.uint8))
  contour=max(cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2],key=cv2.contourArea)
  tx,ty,tw,th=cv2.boundingRect(contour)
  visible_z=size[2]*(.5-(ty+th/2)/texture.shape[0])
  horizontal_bound=abs(size[0]*((tx+tw/2)/texture.shape[1]-.5))
  faces=[]
  for side in [-1,1]:
   point=matrix@np.array([0,side*size[1]/2,visible_z,1]);normal=matrix[:3,:3]@np.array([0,side,0])
   faces.append(dict(id='minus_y' if side<0 else 'plus_y',point_xyz_m=point[:3].tolist(),normal_xy=normal[:2].tolist()))
  zone='main_'+category.lower()
  landmarks.append(dict(id=category.lower()+'_original',type=category,zone=zone,position_xy_m=centre[:2].tolist(),static_confirmed=sdf.findtext('static','false').lower() in ('true','1'),
    orientation_rad=math.atan2(matrix[1,0],matrix[0,0]),size_m=size,faces=faces,frame='map',
    measured_point='Colour silhouette bbox centre on visible broad face; vertical centre derived from original texture, not SDF box centre',
    visible_geometry=dict(texture=str(texture_path.relative_to(ROOT)),texture_size=[texture.shape[1],texture.shape[0]],colour_bbox=[tx,ty,tw,th],
      vertical_extent_m=size[2]*th/texture.shape[0],local_centre_z_m=visible_z,horizontal_centre_offset_bound_m=horizontal_bound,
      horizontal_convention='Face centre X with symmetric UV ambiguity bounded by reported offset; add to measurement uncertainty'),
    source=dict(world=str(WORLD.relative_to(ROOT)),model=str((MODELS/model/'model.sdf').relative_to(ROOT)),
      include_pose=inc.findtext('pose'),model_pose=sdf.findtext('pose','0 0 0 0 0 0'),include_semantics='include/pose overrides model/pose per SDF 1.6; link and visual poses compose',link_pose=link.findtext('pose','0 0 0 0 0 0'),visual_pose=visual.findtext('pose','0 0 0 0 0 0')),
    distance_range_m=[.49,1.04],max_bearing_deg=35,max_view_angle_deg=45,minimum_quality=.72))
  zones.append(dict(id=zone,bounds_xy_m=[float(centre[0]-1.2),float(centre[1]-1.2),float(centre[0]+1.2),float(centre[1]+1.2)],landmarks=[landmarks[-1]['id']],
    entry='Estimated map pose inside bounds, with unique class+range+bearing+visible-face association',
    limitation='Surveyed static map; main mission traversal not yet verified; one landmark corrects position conditional on odometry heading'))
 # Mission replaces colour variants at the same static SDF housing pose. Check
 # ALL variants rather than assuming model origin is the visible housing centre.
 variants=[]
 for colour in ('red','yellow','green'):
  path=MODELS/('traffic_light_'+colour)/'model.sdf';model=ET.parse(str(path)).getroot().find('model');link=model.find('link');visual=link.find('visual')
  assert model.findtext('static','false').lower() in ('true','1'),'Light housing must be declared static'
  matrix=transform(model.findtext('pose'))@transform(link.findtext('pose'))@transform(visual.findtext('pose'))
  size=list(map(float,visual.findtext('geometry/box/size').split()));variants.append((matrix,size,path))
 assert all(np.allclose(v[0],variants[0][0],atol=1e-6) and v[1]==variants[0][1] for v in variants),'Light housings differ; do not map as one static landmark'
 matrix,size,path=variants[0];centre=matrix[:3,3];faces=[]
 for side in (-1,1):
  point=matrix@np.array([0,side*size[1]/2,0,1]);normal=matrix[:3,:3]@np.array([0,side,0])
  faces.append(dict(id=str(side),point_xyz_m=point[:3].tolist(),normal_xy=normal[:2].tolist()))
 landmarks.append(dict(id='main_light_original',type='TRAFFIC_LIGHT',zone='main_start_light',static_confirmed=True,position_xy_m=centre[:2].tolist(),orientation_rad=math.atan2(matrix[1,0],matrix[0,0]),
  size_m=size,faces=faces,frame='map',measured_point='Centre of detected static dark housing broad face, independent of lamp colour',
  source=dict(models=[str(v[2].relative_to(ROOT)) for v in variants],mission='core_node_mission:setTraffic; identity spawn pose; same nested visual pose in all three originals',visual_pose=visual.findtext('pose')),
  distance_range_m=[.49,1.04],max_bearing_deg=35,max_view_angle_deg=45,minimum_quality=.72))
 zones.append(dict(id='main_start_light',bounds_xy_m=[.1,-2.8,1.5,-1.1],landmarks=['main_light_original'],entry='Unique static housing at validated range; colour is not an identity',limitation='Housing replacement can temporarily remove observation'))
 excluded=[x for x in landmarks if not x['static_confirmed']]
 for x in excluded:x['rejection_reason']='Original model is not declared static; real .75m view also remained template-ambiguous. Not eligible for correction.'
 landmarks=[x for x in landmarks if x['static_confirmed']];zones=[z for z in zones if all(any(lm['id']==i for lm in landmarks) for i in z['landmarks'])]
 return dict(version=1,map_id='autorace-static-sdf-v3',frame='map',initial_pose_m_rad=[.8,-1.747,0.],landmarks=landmarks,zones=zones,survey_excluded=excluded,
  settings=dict(max_age_s=.6,future_tolerance_s=.1,history_seconds=3.,max_history=512,maximum_history_gap_s=.25,
   innovation_position_m=.30,innovation_bearing_deg=18.,innovation_heading_deg=15.,maximum_update_m=.04,maximum_update_heading_deg=1.5,
   confirmation_frames=3,minimum_frame_spacing_s=.12,confirmation_innovation_spread_m=.06,correction_interval_s=.5,gain_max=.5,
   minimum_pair_baseline_m=.3,minimum_pair_bearing_span_deg=20.,maximum_pair_fit_rms_m=.06,initial_position_sigma_m=.15,initial_heading_sigma_deg=6.,
   minimum_position_sigma_m=.04,position_drift_per_m=.05,heading_drift_deg_per_m=4.,position_drift_per_s=.001,heading_drift_deg_per_s=.02),
  exclusions={'BARRIER':'Moving beam is not a static metric landmark; detector has no reliable range to fixed base.'})
if __name__=='__main__':
 data=build();(ROOT/'config/localization_landmarks.json').write_text(json.dumps(data,indent=2)+'\n');print(json.dumps(data,indent=2))
