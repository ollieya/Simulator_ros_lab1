import json
import math
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

from robot_panel.route_trial import RouteTrial


ROOT=Path(__file__).resolve().parents[1]


class TeachingWorldTests(unittest.TestCase):
    def test_closed_survey_and_unique_physical_scene_objects(self):
        config=json.loads((ROOT/'config/lab1_teaching_track.json').read_text())
        waypoints=config['route_waypoints']
        self.assertEqual(waypoints[0],waypoints[-1])
        self.assertEqual(len(config['junctions']),2)
        self.assertEqual(len(config['occupied_bay_positions']),2)
        route=RouteTrial(config['curve_start_x_m'],config['radius_m'],config['lane_width_m'],
                         config['initial_robot'][1],config['control_y_m'])
        self.assertAlmostEqual(route.tangent(route.end_arc+.1),math.pi/2)
        world=ET.parse(ROOT/'worlds/lab1_teaching_track.world').find('world')
        models={m.get('name'):m for m in world.findall('model')}
        for name in ('teaching_barrier','parked_vehicle','maze_walls','maze_cylinders'):
            self.assertEqual(len(models[name].findall('.//collision')),len(models[name].findall('.//visual')))
        self.assertEqual(len(models['maze_cylinders'].findall('.//collision/geometry/cylinder')),4)
        self.assertIsNone(world.find('.//plugin'))

    def test_world_mounts_local_paint_and_original_signs(self):
        world=ET.parse(ROOT/'worlds/lab1_teaching_track.world').find('world')
        uris=[node.text for node in world.findall('.//uri')]
        for name in ('left.dae','right.dae'):
            self.assertIn('model://lab1_teaching/'+name,uris)
            self.assertTrue((ROOT/'models/lab1_teaching'/name).is_file())
        for name in ('traffic_parking','traffic_stop','traffic_tunnel','traffic_light_green'):
            self.assertIn('model://turtlebot3_autorace_2020/'+name,uris)
