#!/usr/bin/env python3
"""Three static original world landmarks, unchanged models/robot; no fake images."""
import json,os,pathlib,xml.etree.ElementTree as ET
ROOT=pathlib.Path(__file__).resolve().parents[1];OUT=pathlib.Path(os.environ.get('ROS_LAB_LOCALIZATION_FIXTURE_ROOT',str(ROOT/'evidence/localization/fixture')));OUT.mkdir(parents=True,exist_ok=True)
source=ET.parse(str(ROOT/'catkin_ws/src/turtlebot3_simulations/turtlebot3_gazebo/worlds/turtlebot3_autorace_2020.world')).getroot().find('world')
sdf=ET.Element('sdf',version='1.6');world=ET.SubElement(sdf,'world',name='localization_fixture')
for uri in ('sun','ground_plane'):ET.SubElement(ET.SubElement(world,'include'),'uri').text='model://'+uri
scene=ET.SubElement(world,'scene');ET.SubElement(scene,'ambient').text='.6 .6 .6 1';ET.SubElement(scene,'shadows').text='false'
physics=ET.SubElement(world,'physics',name='default',type='ode');ET.SubElement(physics,'max_step_size').text='.001';ET.SubElement(physics,'real_time_update_rate').text='1000'
for inc in source.findall('include'):
 if inc.findtext('uri').split('/')[-1] in ('traffic_parking','traffic_stop','traffic_tunnel'):world.append(inc)
ET.SubElement(ET.SubElement(world,'include'),'uri').text='model://turtlebot3_autorace_2020/traffic_light_red'
model=ET.SubElement(world,'model',name='localization_test_walls');ET.SubElement(model,'static').text='true';link=ET.SubElement(model,'link',name='walls')
for i,(pose,size) in enumerate([('-3.3 .5 .2',' .04 7 .4'),('2.5 .5 .2','.04 7 .4'),('-.4 -3 .2','5.8 .04 .4'),('-.4 4 .2','5.8 .04 .4')]):
 for kind in ('collision','visual'):
  item=ET.SubElement(link,kind,name=kind+str(i));ET.SubElement(item,'pose').text=pose+' 0 0 0';ET.SubElement(ET.SubElement(ET.SubElement(item,'geometry'),'box'),'size').text=size
ET.ElementTree(sdf).write(str(OUT/'fixture.world'),encoding='utf-8',xml_declaration=True)
(OUT/'placements.json').write_text(json.dumps({'parking':[-.01,1.95,0.],'stop':[-2.10,1.04,0.],'light':[.55,-1.95,0.],'excluded_tunnel_trial':[-1.544,-.75,1.5707963267948966]},indent=2))
print(OUT/'fixture.world')
