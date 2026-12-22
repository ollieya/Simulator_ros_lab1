#!/usr/bin/env python3
"""Copy the original camera XML into a separate empty world; originals are read-only."""
import pathlib
import xml.etree.ElementTree as ET

ROOT = pathlib.Path(__file__).resolve().parents[1]
DIRECTORY = ROOT/'evidence/objects'
DIRECTORY.mkdir(parents=True, exist_ok=True)
original = ET.parse(str(ROOT/'catkin_ws/src/turtlebot3/turtlebot3_description/urdf/turtlebot3_burger_for_autorace_2020.gazebo.xacro'))
sensor = original.find(".//sensor[@type='wideanglecamera']")
sensor.find('update_rate').text = '10'
# The plugin publishes real rendered frames on the private ROS master only.
sdf = ET.Element('sdf', version='1.6')
world = ET.SubElement(sdf, 'world', name='objects_fixture')
for uri in ('model://sun', 'model://ground_plane'):
    ET.SubElement(ET.SubElement(world, 'include'), 'uri').text = uri
physics = ET.SubElement(world, 'physics', name='default', type='ode')
ET.SubElement(physics, 'max_step_size').text = '0.001'
ET.SubElement(physics, 'real_time_update_rate').text = '300'
scene = ET.SubElement(world, 'scene')
ET.SubElement(scene, 'ambient').text = '0.6 0.6 0.6 1'
ET.SubElement(scene, 'background').text = '0.65 0.7 0.75 1'
model = ET.SubElement(world, 'model', name='fixture_camera')
ET.SubElement(model, 'static').text = 'true'
ET.SubElement(model, 'pose').text = '0.043 0 0.129 0 0 0'
link = ET.SubElement(model, 'link', name='camera_frame')
link.append(sensor)
ET.ElementTree(sdf).write(str(DIRECTORY/'fixture.world'), encoding='utf-8', xml_declaration=True)
print(DIRECTORY/'fixture.world')
