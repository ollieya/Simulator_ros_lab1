"""The active protection alone decides geometry, common vetoes always apply."""
import unittest
import math
from pathlib import Path

from robot_panel.curve_safety import arbitrate_protection, collision_rectangles, straight_static_clearance, swept_sector
from robot_panel.lane_controller import LaneController
from robot_panel.lidar_processing import RigidTransform


class ArbitrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        urdf = Path(__file__).resolve().parents[1]/'evidence/robot_stage1.urdf'
        cls.rectangles = collision_rectangles(urdf.read_text(encoding='utf-8'))

    def test_legacy_default_and_verified_side_echo(self):
        legacy = dict(clear=False, reason='side echo')
        swept = dict(clear=True, reason='same-plane coverage')
        self.assertFalse(arbitrate_protection(legacy)['clear'])
        verdict = arbitrate_protection(legacy, swept, verified=True, static_gap_m=.021)
        self.assertTrue(verdict['clear'])
        self.assertEqual(verdict['mode'], 'VERIFIED_SWEPT_VOLUME')

    def test_unknown_or_insufficient_reserve_never_falls_back(self):
        legacy = dict(clear=True, reason='disk clear')
        for swept, gap, veto in ((None,.021,None),
                                 (dict(clear=False, reason='unknown coverage'),.021,None),
                                 (dict(clear=True, reason='planar clear'),0.,None),
                                 (dict(clear=True, reason='planar clear'),.021,'stale odometry')):
            with self.subTest(swept=swept,gap=gap,veto=veto):
                verdict = arbitrate_protection(legacy,swept,verified=True,static_gap_m=gap,veto=veto)
                self.assertFalse(verdict['clear'])
                self.assertEqual(verdict['mode'],'VERIFIED_SWEPT_VOLUME')

    def test_static_lane_reserve_and_near_turn_obstacle(self):
        boxes = [[.48749,-.26001,.51251,-.13999]]
        clear = straight_static_clearance(self.rectangles,(.285,.001,0.),.06,.162,boxes,.113,
                                          x_error=.04,y_error=.008)
        self.assertGreater(clear['obstacle_m'],.025)
        self.assertGreater(clear['lane_m'],.004)
        outside = straight_static_clearance(self.rectangles,(.285,.04,0.),.06,.162,boxes,.113,
                                            x_error=.04,y_error=.008)
        self.assertLess(outside['lane_m'],0.)
        raw = dict(ranges=[1.5]*360,angle_min=0.,angle_max=2*math.pi,angle_increment=2*math.pi/359,
                   range_min=.12, range_max=3.5, frame='base_scan',arrived=1.,stamp_ns=1000000000)
        raw['ranges'][15] = .18
        tf = RigidTransform((-.032,0.,.172))
        turn = swept_sector(raw,tf,.01,2.,now=1.,clock_ns=1000000000,rectangles=self.rectangles)
        self.assertFalse(turn['clear'])
        self.assertIn(15,turn['blocked_indices'])

    def test_verified_vetoes_missing_tf_pose_and_speed(self):
        nav = LaneController()
        nav.stock_collision = self.rectangles
        legacy = dict(clear=True,reason='disk clear')
        good_light = dict(position_base_link_m=[.25,-.20],distance_uncertainty_m=.03,
                          navigation_usable=True)
        for scan, speed, pose, light, expected in (
                ({},.01,(.25,0.,0.),good_light,'LaserScan'),
                ({},.011,(.25,0.,0.),good_light,'скорость'),
                ({},.01,(.25,.02,0.),good_light,'поза'),
                ({},.01,(.25,0.,0.),dict(good_light,position_base_link_m=[.50,-.20]),'расходится')):
            with self.subTest(expected=expected):
                result = nav._arbitrate_traffic(legacy,scan,1.,1000000000,speed,0.,pose,0.,light,.25)
                self.assertFalse(result['clear'])
                self.assertIn(expected,result['reason'])
