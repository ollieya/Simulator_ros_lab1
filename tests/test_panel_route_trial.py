import math
from types import SimpleNamespace
import unittest

from robot_panel.lane_controller import LaneController
from robot_panel.route_trial import RouteTrial, observed_exit, visual_center
from test_panel_navigation import inputs


class RouteTrialTests(unittest.TestCase):
    def test_teaching_route_has_continuous_quarter_turn_and_latched_goal(self):
        route = RouteTrial(.26,.60,.36,-.02,.795)
        self.assertAlmostEqual(route.point(route.end_arc)[0],.86)
        self.assertAlmostEqual(route.point(route.end_arc+.195)[1],.795)
        before=route.point(route.end_arc-1e-6)
        after=route.point(route.end_arc+1e-6)
        self.assertLess(math.dist(before,after),3e-6)
        progress,lateral,heading,_,target=route.target(.86,.80,math.pi/2)
        self.assertGreater(target[0],0.)
        self.assertTrue(route.reached(progress,lateral,heading))
        self.assertFalse(route.reached(progress,.03,heading))
        self.assertFalse(route.reached(progress,lateral,.15))

    def test_exit_camera_separates_heading_from_lateral_error(self):
        camera=SimpleNamespace(ppm=798.75,reference_x=319.5,far_m=.72)
        slope=math.tan(math.radians(12))
        points=[[camera.reference_x-camera.ppm*x*slope,(camera.far_m-x)*camera.ppm]
                for x in (.15,.18,.21,.25,.28,.32,.36)]
        lane=dict(state='detected',quality=.9,width_px=.36*camera.ppm,center_points=points)
        intercept,heading,_=observed_exit(lane,camera,0.,0.)
        self.assertAlmostEqual(intercept,0.)
        self.assertAlmostEqual(math.degrees(heading),12.)
        self.assertIsNone(observed_exit(lane,camera,.04,0.))
        self.assertIsNone(observed_exit(lane,camera,0.,math.radians(-8)))
        self.assertIsNotNone(observed_exit(lane,camera,0.,math.radians(11),tracking=True))
        self.assertIsNone(observed_exit(lane,camera,0.,math.radians(7),tracking=True))
    def test_straight_and_arc_have_forward_goals_with_right_steering_sign(self):
        route = RouteTrial(.25, .6, .28)
        self.assertAlmostEqual(route.target(0., -.025, 0.)[-1][1], .025)
        x, y = route.point(.4)
        progress, lateral, heading_error, _, target = route.target(x, y, .15/.6)
        self.assertAlmostEqual(progress, .4)
        self.assertAlmostEqual(lateral, 0.)
        self.assertAlmostEqual(heading_error, 0.)
        self.assertGreater(target[0], 0.)
        self.assertGreater(target[1], 0.)

    def test_single_color_offset_is_signed_in_metres(self):
        for side, position in [('left', 270.), ('right', 382.)]:
            lane = {'state': 'partial', side: {'state': 'detected', 'position_x':position, 'quality':.9}}
            result, kind = visual_center(lane, .28, 400., 320., .65)
            self.assertEqual(kind, 'single')
            self.assertAlmostEqual(result, -.015)

    def test_route_reuses_freshness_estop_and_lidar_and_clears_on_source_change(self):
        controller = LaneController()
        controller.configure(True)
        controller.route_trial = RouteTrial(.25, 2., .28)
        for i in range(4):
            now = 1+i*.1
            stamp = int(now*1e9)
            lane, encoder, scan = inputs(stamp=stamp, now=now)
            encoder.update(x=0., y=0., heading_deg=0.)
            result = controller.update(lane, encoder, scan, now, stamp)
        self.assertTrue(result['can_start'])
        self.assertTrue(controller.start(now=now))
        scan['safety_points'].append([.15, 0.])
        result = controller.update(lane, encoder, scan, now, stamp)
        self.assertEqual((result['v'], result['omega']), (0., 0.))
        self.assertFalse(result['following'])
        stop_reason=result['reason']
        scan['safety_points'].pop()
        recovered=controller.update(lane,encoder,scan,now,stamp)
        self.assertFalse(recovered['following'])
        self.assertEqual(recovered['route_stop_reason'],stop_reason)
        controller.configure(False)
        self.assertIsNone(controller.route_trial)

    def test_repeated_measurement_can_refresh_command_only_until_image_deadline(self):
        controller = LaneController()
        controller.configure(True)
        controller.route_trial = RouteTrial(.26, .60, .36, -.02, .795)
        for now in (1., 1.1, 1.2):
            stamp = round(now*1e9)
            lane, encoder, scan = inputs(stamp=stamp, now=now)
            encoder.update(x=0., y=0., heading_deg=0.)
            controller.update(lane, encoder, scan, now, stamp)
        self.assertTrue(controller.start(now=1.2))
        for now in (1.4, 1.6, 1.75):
            stamp = round(now*1e9)
            encoder.update(arrived=now, stamp_ns=stamp)
            scan.update(arrived=now, stamp_ns=stamp)
            output = controller.update(lane, encoder, scan, now, stamp)
            self.assertTrue(output['following'])
            self.assertLessEqual(output['valid_until'], lane['arrived']+controller.config.data['camera_max_age_s'])
        encoder.update(arrived=1.81, stamp_ns=1_810_000_000)
        scan.update(arrived=1.81, stamp_ns=1_810_000_000)
        output = controller.update(lane, encoder, scan, 1.81, 1_810_000_000)
        self.assertEqual(output['state'], 'LOST_LANE')
        self.assertEqual((output['v'], output['omega']), (0., 0.))


if __name__ == '__main__':
    unittest.main()
