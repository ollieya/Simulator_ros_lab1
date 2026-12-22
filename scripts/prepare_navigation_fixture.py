#!/usr/bin/env python3
"""Generate a physical, isolated lane test road (no camera image injection).

Own test geometry only. Unmodified original TurtleBot3/optics are used by launch.
Straight then radius 2m left arc; yellow is always the left boundary.
"""
import json
import argparse
import math
import pathlib
import xml.etree.ElementTree as ET

ROOT=pathlib.Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--output',type=pathlib.Path,default=ROOT/'evidence/navigation')
parser.add_argument('--lane-width',type=float,default=.25)
parser.add_argument('--radius',type=float,default=2.)
parser.add_argument('--curve-start',type=float,default=.25)
args=parser.parse_args()
if not .20 <= args.lane_width <= .40:
    parser.error('Lane width outside the calibrated test range')
if not .55 <= args.radius <= 2.1 or not .08 <= args.curve_start <= .30:
    parser.error('Unsupported route trial radius or tangent')
OUT=args.output.resolve(); OUT.mkdir(parents=True,exist_ok=True)
sdf=ET.Element('sdf',version='1.6'); world=ET.SubElement(sdf,'world',name='navigation_fixture')
for name in ('sun','ground_plane'): ET.SubElement(ET.SubElement(world,'include'),'uri').text='model://'+name
physics=ET.SubElement(world,'physics',name='default',type='ode')
ET.SubElement(physics,'max_step_size').text='.001'; ET.SubElement(physics,'real_time_update_rate').text='1000'
scene=ET.SubElement(world,'scene'); ET.SubElement(scene,'ambient').text='.6 .6 .6 1'
# Match the production track's rendering policy. Shadow mapping in llvmpipe
# stalls sensor rendering; robot optics, image size/rates and road stay identical.
ET.SubElement(scene,'shadows').text='false'
floor=ET.SubElement(world,'model',name='navigation_test_road'); ET.SubElement(floor,'static').text='true'
link=ET.SubElement(floor,'link',name='road')


def box(parent,name,centre,size,yaw,colour,collision=False):
    visual=ET.SubElement(parent,'visual',name=name)
    ET.SubElement(visual,'pose').text='{} {} {} 0 0 {}'.format(*centre,yaw)
    ET.SubElement(ET.SubElement(ET.SubElement(visual,'geometry'),'box'),'size').text=' '.join(map(str,size))
    ET.SubElement(visual,'cast_shadows').text='false'
    material=ET.SubElement(visual,'material')
    for key in ('ambient','diffuse'): ET.SubElement(material,key).text=colour
    if collision:
        col=ET.SubElement(parent,'collision',name=name+'_collision')
        ET.SubElement(col,'pose').text='{} {} {} 0 0 {}'.format(*centre,yaw)
        ET.SubElement(ET.SubElement(ET.SubElement(col,'geometry'),'box'),'size').text=' '.join(map(str,size))


box(link,'black_road',[.6,.3,.0002],[4,4,.0004],0,'0 0 0 1')
curve_start=args.curve_start; radius=args.radius; width=args.lane_width
paths={1:[], -1:[]}
for i in range(36):
    x=-.45+i*(curve_start+.45)/35
    for side,colour in ((1,'1 1 0 1'),(-1,'1 1 1 1')):
        paths[side].append((x,side*width/2,0.))
for i in range(1,min(66,int(radius*1.42/.02)+1)):
    angle=i*.02/radius
    for side,colour in ((1,'1 1 0 1'),(-1,'1 1 1 1')):
        r=radius-side*width/2
        x=curve_start+r*math.sin(angle); y=radius-r*math.cos(angle)
        paths[side].append((x,y,angle))


def mesh_strip(path, filename):
    # Two draw calls instead of hundreds of separate visual boxes: identical
    # physical lane geometry, much less llvmpipe overhead on the sensor threads.
    vertices=[]
    for x,y,angle in path:
        for side in (1,-1): vertices.extend((x-side*.005*math.sin(angle),y+side*.005*math.cos(angle),.001))
    faces=[]
    for i in range(len(path)-1): faces.extend((2*i,2*i+1,2*i+3,2*i,2*i+3,2*i+2))
    dae='''<?xml version="1.0"?><COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
<asset><unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>
<library_effects><effect id="effect"><profile_COMMON><technique sid="common"><lambert><ambient><color>1 1 1 1</color></ambient><diffuse><color>1 1 1 1</color></diffuse></lambert></technique></profile_COMMON></effect></library_effects>
<library_materials><material id="material"><instance_effect url="#effect"/></material></library_materials>
<library_geometries><geometry id="strip"><mesh><source id="positions"><float_array id="array" count="{count}">{vertices}</float_array><technique_common><accessor source="#array" count="{vertex_count}" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source><vertices id="vtx"><input semantic="POSITION" source="#positions"/></vertices><triangles count="{triangles}" material="mat"><input semantic="VERTEX" source="#vtx" offset="0"/><p>{faces}</p></triangles></mesh></geometry></library_geometries>
<library_visual_scenes><visual_scene id="scene"><node id="road"><instance_geometry url="#strip"><bind_material><technique_common><instance_material symbol="mat" target="#material"/></technique_common></bind_material></instance_geometry></node></visual_scene></library_visual_scenes><scene><instance_visual_scene url="#scene"/></scene></COLLADA>'''
    (OUT/filename).write_text(dae.format(count=len(vertices),vertices=' '.join(map(str,vertices)),vertex_count=len(vertices)//3,triangles=len(faces)//3,faces=' '.join(map(str,faces))))


for side,colour in ((1,'1 1 0 1'),(-1,'1 1 1 1')):
    name='left' if side==1 else 'right'; filename=name+'_stripe.dae';mesh_strip(paths[side],filename)
    visual=ET.SubElement(link,'visual',name=name+'_boundary')
    ET.SubElement(visual,'cast_shadows').text='false'
    mesh=ET.SubElement(ET.SubElement(visual,'geometry'),'mesh')
    ET.SubElement(mesh,'uri').text='file://'+str(OUT/filename)
    material=ET.SubElement(visual,'material')
    for key in ('ambient','diffuse'):ET.SubElement(material,key).text=colour
    # Test fiducials use fixed bright colours, independent of DAE importer normal
    # defaults; detector HSV thresholds and production camera stay unchanged.
    ET.SubElement(material,'emissive').text=colour
# Distant walls supply real full lidar coverage; they are outside the test lane.
for i,(centre,size) in enumerate((([.5,-1.5,.2],[4,.04,.4]),([.5,2.,.2],[4,.04,.4]),([-1.2,.25,.2],[.04,3.5,.4]),([2.2,.25,.2],[.04,3.5,.4]))):
    box(link,'wall_'+str(i),centre,size,0,'.4 .4 .4 1',True)
ET.ElementTree(sdf).write(str(OUT/'fixture.world'),encoding='utf-8',xml_declaration=True)
(OUT/'fixture_description.json').write_text(json.dumps(dict(isolated=True,road='straight_then_left_arc',
    curve_start_x_m=curve_start,radius_m=radius,lane_width_m=width,initial_robot=[0,-.025,0],
    geometry='Own test boxes, real Gazebo rendering; no image overlay used for detection'),indent=2)+'\n')
print(OUT/'fixture.world')
