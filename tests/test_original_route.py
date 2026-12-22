import math
from pathlib import Path
import unittest
from types import SimpleNamespace

from robot_panel.lane_controller import LaneController
from robot_panel.curve_safety import collision_rectangles
from robot_panel.lidar_processing import RigidTransform
from robot_panel.original_route import OriginalRoute
from robot_panel.route_trial import observed_exit
from test_panel_navigation import inputs


class OriginalRouteTests(unittest.TestCase):
    def test_transition_requires_raw_sweep_and_keeps_the_legacy_guard(self):
        route = OriginalRoute.load('continuous')
        nav = LaneController()
        nav.configure(True)
        nav.route_trial = route
        urdf = Path(__file__).resolve().parents[1]/'evidence/robot_stage1.urdf'
        nav.stock_collision = collision_rectangles(urdf.read_text(encoding='utf-8'))
        transform = RigidTransform((-.032,0.,.172))

        def update(now, x, ranges=None, blocked=False):
            stamp = round(now*1e9)
            lane, encoder, scan = inputs(error=-.003, stamp=stamp, now=now)
            encoder.update(x=x, y=0., heading_deg=0., path_m=x)
            if blocked:
                scan['safety_points'].append([.16,0.])
            if ranges is not None:
                scan['sweep_input'] = (dict(ranges=ranges, angle_min=0., angle_max=2*math.pi,
                    angle_increment=2*math.pi/359, range_min=.12, range_max=3.5, frame='base_scan',
                    arrived=now, stamp_ns=stamp), transform)
            return nav.update(lane, encoder, scan, now, stamp, route_signal_until=now+.2)

        for now in (1.,1.1,1.2,1.3):
            update(now, 0.)
        self.assertTrue(nav.start(now=1.3))
        update(1.4,.20)
        update(1.45,.22)
        result = update(1.5,.242,[1.5]*360)
        self.assertTrue(result['following'])
        self.assertGreater(result['v'],0.)
        self.assertEqual(result['transition_status'],'admitted')
        result = update(1.6,.243,[1.5]*360,blocked=True)
        self.assertFalse(result['following'])
        self.assertEqual(result['transition_status'],'blocked')
        self.assertEqual((result['v'],result['omega']),(0.,0.))
        self.assertIn('Препятствие', result['route_stop_reason'])
        result = update(1.7,.243)
        self.assertIn('Препятствие', result['route_stop_reason'])

    def test_red_wait_preserves_start_but_source_loss_cancels_it(self):
        nav = LaneController()
        nav.configure(True)
        nav.route_trial = OriginalRoute.load('continuous')

        def update(now, color, *, stale=False):
            stamp = round(now*1e9)
            lane, encoder, scan = inputs(error=-.003, stamp=stamp, now=now)
            encoder.update(x=.15, y=0., heading_deg=0., path_m=.15)
            if stale:
                lane['arrived'] = now-1.
            return nav.update(lane, encoder, scan, now, stamp, route_signal_until=now+.2, route_signal=color)

        for now in (1.,1.1,1.2,1.3):
            update(now,'green')
        self.assertTrue(nav.start(now=1.3))
        self.assertEqual(update(1.4,'red')['state'],'WAIT_SIGNAL')
        self.assertTrue(nav.requested)
        self.assertEqual(update(1.5,'green')['state'],'FOLLOWING')
        self.assertEqual(update(1.6,'red')['v'],0.)
        self.assertEqual(update(1.7,'red',stale=True)['state'],'LOST_LANE')
        self.assertFalse(nav.requested)
        self.assertNotEqual(update(1.8,'green')['state'],'FOLLOWING')

    def test_continuous_route_passes_trial_end_without_second_start(self):
        route = OriginalRoute.load('continuous')
        nav = LaneController()
        nav.configure(True)
        nav.route_trial = route

        def update(now, x):
            stamp = round(now*1e9)
            lane, encoder, scan = inputs(error=-.003, stamp=stamp, now=now)
            encoder.update(x=x, y=0., heading_deg=0., path_m=x)
            return nav.update(lane, encoder, scan, now, stamp, route_signal_until=now+.2)

        for now in (1., 1.1, 1.2, 1.3):
            result = update(now, 0.)
        self.assertTrue(result['can_start'])
        self.assertTrue(nav.start(now=1.3))
        update(1.4, .10)
        result = update(1.5, .233)
        self.assertTrue(result['following'])
        self.assertGreater(result['v'], 0.)
        self.assertEqual(result['route_section'], 'Перед светофором')
        result = update(1.6, route.approach_end)
        self.assertEqual(result['state'], 'PAUSED')
        self.assertIn('LaserScan', result['reason'])
        self.assertEqual((result['v'],result['omega']), (0.,0.))
        self.assertFalse(nav.start(now=1.6))

    def test_stages_fit_geometry_and_only_straight_is_admitted(self):
        a,b,c,d,e=(OriginalRoute.load(stage) for stage in 'ABCDE')
        self.assertLess(a.approach_end,b.approach_end)
        self.assertLess(b.max_path,c.curve_start)
        self.assertAlmostEqual(c.approach_end,c.curve_start)
        self.assertAlmostEqual(d.tangent(d.approach_end),math.radians(12))
        self.assertAlmostEqual(e.approach_end,e.end_arc+.10)
        self.assertEqual([r.enabled_for_trial for r in (a,b,c,d,e)],[True,False,False,False,False])
        for route in (a,b,c,d,e):
            self.assertGreater(route.max_time,route.max_path/route.speed)

    def test_original_arc_and_exit(self):
        route=OriginalRoute.load()
        progress=route.curve_start+route.radius*math.pi/4
        x,y=route.point(progress)
        p,error,heading,_,local=route.target(x,y,math.pi/4)
        self.assertAlmostEqual(p,progress)
        self.assertAlmostEqual(error,0.)
        self.assertAlmostEqual(heading,0.)
        self.assertAlmostEqual(.01*2*local[1]/(local[0]**2+local[1]**2),.01/route.radius)
        self.assertAlmostEqual(route.point(route.end_arc+.05)[1],route.radius+.05)
        self.assertLess(route.approach_end,route.curve_start)

    def test_exit_requires_observed_stock_lane_width(self):
        camera = SimpleNamespace(ppm=800., far_m=.55, reference_x=320.)
        lane = dict(state='detected', quality=.94, width_px=200.,
                    center_points=[[320.,(.55-x)*800] for x in (.16,.20,.25,.30,.36)])
        self.assertIsNone(observed_exit(lane,camera,0.,0.))
        observation = observed_exit(lane,camera,0.,0.,width_range=(.23,.275))
        self.assertIsNotNone(observation)
        self.assertAlmostEqual(observation[1],0.)
        lane['state'] = 'partial'
        self.assertIsNone(observed_exit(lane,camera,0.,0.,width_range=(.23,.275)))

    def test_green_lease_and_arc_is_not_admitted(self):
        nav=LaneController(); nav.configure(True); nav.route_trial=OriginalRoute.load()
        for i in range(4):
            now=1.+i*.1
            stamp=round(now*1e9)
            lane,encoder,scan=inputs(error=-.003,stamp=stamp,now=now)
            encoder.update(x=0.,y=0.,heading_deg=0.)
            result=nav.update(lane,encoder,scan,now,stamp,route_signal_until=now+.08)
        self.assertTrue(result['can_start'])
        self.assertAlmostEqual(result['valid_until'],now+.08)
        self.assertEqual(result['v'],0.)
        self.assertTrue(nav.start(now=now))
        result=nav.update(lane,encoder,scan,now,stamp)
        self.assertFalse(result['following'])
        self.assertEqual((result['v'],result['omega']),(0.,0.))
        encoder['x']=nav.route_trial.curve_start
        result=nav.update(lane,encoder,scan,now,stamp,route_signal_until=now+.08)
        self.assertFalse(result['can_start'])
        self.assertEqual(result['v'],0.)

    def test_stock_route_stops_for_camera_lidar_and_stage_limits(self):
        for failure in ('camera','lidar','path','time','estop'):
            with self.subTest(failure=failure):
                nav=LaneController()
                nav.configure(True)
                nav.route_trial=OriginalRoute.load('B')

                def observations(now):
                    stamp=round(now*1e9)
                    lane,encoder,scan=inputs(error=-.003,stamp=stamp,now=now)
                    encoder.update(x=0.,y=0.,heading_deg=0.)
                    return lane,encoder,scan,stamp

                for now in (1.,1.1,1.2,1.3):
                    nav.update(*observations(now)[:3],now,round(now*1e9),route_signal_until=now+.2)
                self.assertTrue(nav.start(now=1.3))
                nav.update(*observations(1.4)[:3],1.4,1400000000,route_signal_until=1.6)
                now=1.5 if failure!='time' else 1.5+nav.route_trial.max_time
                lane,encoder,scan,stamp=observations(now)
                if failure=='camera':
                    lane['arrived']=now-.61
                elif failure=='lidar':
                    scan['safety_points'].append([.16,0.])
                elif failure=='path':
                    encoder['path_m']=nav.route_trial.max_path
                result=nav.update(lane,encoder,scan,now,stamp,route_signal_until=now+.2,estop=failure=='estop')
                self.assertFalse(result['following'])
                self.assertEqual((result['v'],result['omega']),(0.,0.))
                if failure=='lidar':
                    self.assertFalse(nav.result['lidar']['clear'])
