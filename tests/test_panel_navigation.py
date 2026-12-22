"""Pure SI controller contracts, single-publisher arbitration and Qt selectors."""
import copy
import json
import math
import time
import unittest
from unittest.mock import patch

from robot_panel.control import ControlConfig, ManualControl
from robot_panel.lane_controller import LaneController, LaneControllerConfig, DEFAULT_CONFIG, lidar_corridor
from robot_panel.navigation_region import classify_region


def inputs(error=.02, heading=0., stamp=1000000000, now=1.):
    ppm = 798.75
    x = 319.5-error*ppm
    lane = dict(state='detected', camera='line', source='bev', arrived=now, stamp_ns=stamp,
        left={'state':'detected'}, right={'state':'detected'}, quality=.9,
        center=[x, 383], offset_px=-error*ppm, direction_deg=-heading, width_px=.25*ppm,
        center_points=[[x+math.tan(math.radians(heading))*(v-383),v] for v in range(50,450,20)],
        sections=[{'width_px':.25*ppm}]*3, reference={'x':319.5,'y':383},
        image_size=[640,480], approximate=False, display_geometry_matches=True,
        calibration_id='autorace-ground-v1/line')
    lane['pixels_per_metre']=ppm
    encoder = dict(state='active', age_s=0., arrived=now, stamp_ns=stamp, revision=0, path_m=0.)
    scan = dict(state='live', arrived=now, stamp_ns=stamp,
        safety_points=[[2*math.cos(i*2*math.pi/360),2*math.sin(i*2*math.pi/360)] for i in range(360)])
    return lane, encoder, scan


def update(controller, error=.02, heading=0., count=4, now=1.):
    for i in range(count):
        stamp=int((now+i*.1)*1e9)
        lane, encoder, scan = inputs(error,heading,stamp,now+i*.1)
        result = controller.update(lane,encoder,scan,now+i*.1,stamp)
    return result


class ControllerTests(unittest.TestCase):
    def controller(self):
        c=LaneController(); c.configure(True); return c

    def test_ready_does_not_move_and_requires_explicit_start(self):
        c=self.controller(); result=update(c)
        self.assertEqual(result['state'],'READY'); self.assertTrue(result['can_start'])
        self.assertEqual((result['v'],result['omega']),(0,0)); self.assertTrue(c.start())
        self.assertEqual(c.linear,0)
        self.assertEqual(c.result['state'],'FOLLOWING')
        self.assertTrue(c.result['following'])

    def test_robot_right_error_corrects_left_and_opposite(self):
        for error in (.02,-.02):
            c=self.controller(); update(c,error); c.start(); r=update(c,error,now=2.)
            self.assertGreater(r['omega']*error,0)
            self.assertAlmostEqual(r['lateral_error_m'],error)

    def test_heading_sign_is_ros_left_positive(self):
        c=self.controller(); r=update(c,error=0,heading=5)
        self.assertGreater(r['virtual_omega'],0)

    def test_limits_and_slew_use_simulation_dt(self):
        c=self.controller(); update(c,error=.06,heading=20); c.start()
        commands=[]
        for i in range(10):
            stamp=2_000_000_000+i*100_000_000
            lane,encoder,scan=inputs(.06,20,stamp,2+i*.1)
            r=c.update(lane,encoder,scan,2+i*.1,stamp); commands.append((r['v'],r['omega']))
            self.assertLessEqual(r['v'],.02); self.assertLessEqual(abs(r['omega']),.12)
        for a,b in zip(commands,commands[1:]):
            self.assertLessEqual(abs(b[0]-a[0]),.0015+1e-9)
            self.assertLessEqual(abs(b[1]-a[1]),.012+1e-9)

    def test_turn_reduces_linear_speed(self):
        straight=update(self.controller(),error=0)
        turn=update(self.controller(),error=.04)
        self.assertLess(turn['virtual_v'],straight['virtual_v'])

    def test_deadbands_and_no_integral(self):
        c=self.controller(); r=update(c,error=.001,heading=.3)
        self.assertEqual(r['virtual_omega'],0); self.assertEqual(c.config.data['ki'],0)

    def test_loss_of_either_line_immediately_zeroes_and_latches(self):
        for side in ('left','right'):
            c=self.controller(); update(c); c.start(); update(c,now=2.)
            lane,e,s=inputs(stamp=3_000_000_000,now=3.)
            lane[side]['state']='missing'
            r=c.update(lane,e,s,3.,3_000_000_000)
            self.assertEqual(r['state'],'LOST_LANE'); self.assertEqual((r['v'],r['omega']),(0,0))
            r=update(c,now=4.)
            self.assertFalse(r['following']); self.assertEqual(r['v'],0)
            self.assertTrue(c.start())

    def test_stale_arrival_and_stale_ros_timestamp_stop(self):
        for kind in ('arrival','ros'):
            c=self.controller(); update(c); c.start()
            lane,e,s=inputs(stamp=3_000_000_000,now=3.)
            if kind=='arrival': lane['arrived']=1.
            else: lane['stamp_ns']=1_000_000_000
            r=c.update(lane,e,s,3.,3_000_000_000)
            self.assertEqual(r['state'],'LOST_LANE'); self.assertFalse(r['following'])

    def test_emergency_has_highest_priority_and_does_not_resume(self):
        c=self.controller(); update(c); c.start()
        lane,e,s=inputs(); r=c.update(lane,e,s,1.,1_000_000_000,estop=True)
        self.assertEqual(r['state'],'EMERGENCY_STOP'); self.assertFalse(c.start())

    def test_bad_encoder_and_revision_change_fault(self):
        for kind in ('fault','revision','stale'):
            c=self.controller(); update(c); c.start()
            lane,e,s=inputs(stamp=3_000_000_000,now=3.)
            if kind=='fault': e['state']='error'
            elif kind=='revision': e['revision']=1
            else: e['age_s']=1.
            r=c.update(lane,e,s,3.,3_000_000_000)
            self.assertEqual(r['state'],'FAULT'); self.assertEqual(r['v'],0)

    def test_all_unverified_sources_are_analysis_only(self):
        for camera,source in (('line','original'),('front','original'),('front','bev')):
            c=self.controller(); c.configure(True,camera,source)
            lane,e,s=inputs(); lane.update(camera=camera,source=source)
            r=c.update(lane,e,s,1.,1_000_000_000)
            self.assertEqual(r['state'],'PAUSED'); self.assertFalse(r['can_start']); self.assertFalse(c.start())
            self.assertEqual((r['camera'],r['source']),(camera,source))

    def test_geometry_axis_and_approximation_gate(self):
        for change in ({'calibration_id':'wrong'},{'approximate':True},{'reference':{'x':320.5}}, {'display_geometry_matches':False}):
            c=self.controller(); lane,e,s=inputs(); lane.update(change)
            self.assertEqual(c.update(lane,e,s,1.,1_000_000_000)['state'],'FAULT')

    def test_bad_config_is_nonfatal_and_disallows_motion(self):
        c=LaneController(path='/missing-controller.json'); c.configure(True)
        lane,e,s=inputs(); self.assertEqual(c.update(lane,e,s,1.,1_000_000_000)['state'],'FAULT')
        data=json.loads(DEFAULT_CONFIG.read_text())
        for key,value in (('ki',1),('cruise_m_s',.3),('maximum_angular_rad_s',math.nan),('camera_max_age_s',10)):
            changed=copy.deepcopy(data); changed[key]=value
            with self.assertRaises(ValueError): LaneControllerConfig(changed)

    def test_repeated_image_is_not_good_frame_confirmation(self):
        c=self.controller(); lane,e,s=inputs()
        for _ in range(8): r=c.update(lane,e,s,1.,1_000_000_000)
        self.assertFalse(r['can_start'])

    def test_corrupt_metadata_fails_closed(self):
        c=self.controller(); lane,e,s=inputs(); lane['offset_px']='broken'
        self.assertEqual(c.update(lane,e,s,1.,1_000_000_000)['state'],'FAULT')

    def test_nonfinite_quality_fails_closed(self):
        c=self.controller(); lane,e,s=inputs(); lane['quality']=float('nan')
        self.assertEqual(c.update(lane,e,s,1.,1_000_000_000)['state'],'FAULT')

    def test_quality_drop_latches_and_recovery_requires_start(self):
        c=self.controller();update(c);c.start();update(c,now=2.)
        lane,e,s=inputs(stamp=3_000_000_000,now=3.);lane['quality']=.64
        r=c.update(lane,e,s,3.,3_000_000_000)
        self.assertEqual(r['state'],'LOST_LANE');self.assertEqual((r['v'],r['omega']),(0,0))
        r=update(c,now=4.)
        self.assertTrue(r['can_start']);self.assertFalse(r['following'])

    def test_both_missing_boundaries_stop(self):
        c=self.controller();update(c);c.start()
        lane,e,s=inputs(stamp=2_000_000_000,now=2.)
        lane.update(state='missing',quality=0.,center=None,center_points=[])
        lane['left']['state']=lane['right']['state']='missing'
        r=c.update(lane,e,s,2.,2_000_000_000)
        self.assertEqual(r['state'],'LOST_LANE');self.assertFalse(r['following'])

    def test_gentle_curve_and_direction_change_keep_si_signs(self):
        c=self.controller();update(c,error=0.,heading=6);c.start()
        r=update(c,error=0.,heading=6,now=2.)
        self.assertEqual(r['region']['type'],'GENTLE_CURVE');self.assertGreater(r['omega'],0)
        r=update(c,error=0.,heading=-6,count=12,now=3.)
        self.assertEqual(r['state'],'FOLLOWING');self.assertLess(r['omega'],0)

    def test_short_trial_distance_limit_stops(self):
        c=self.controller(); update(c); c.start(); update(c,now=2.)
        lane,e,s=inputs(stamp=3_000_000_000,now=3.); e['path_m']=1.
        self.assertEqual(c.update(lane,e,s,3.,3_000_000_000)['state'],'PAUSED')

    def test_intersection_and_missing_region_stop(self):
        c=self.controller(); lane,e,s=inputs()
        lane['left']['reason']='Несколько сопоставимых кандидатов'
        self.assertEqual(classify_region(lane,e,c.config.data['region'])['type'],'INTERSECTION')
        self.assertEqual(c.update(lane,e,s,1.,1_000_000_000)['state'],'LOST_LANE')

    def test_obstacle_corridor_ignores_far_side(self):
        config=LaneControllerConfig.load(); _,_,scan=inputs()
        scan['safety_points'].append([.16,0])
        self.assertFalse(lidar_corridor(scan,1.,1_000_000_000,.015,0,config)['clear'])
        scan['safety_points'][-1]=[.16,.4]
        self.assertTrue(lidar_corridor(scan,1.,1_000_000_000,.015,0,config)['clear'])
        scan['safety_points'][-1]=[-.1,.05]
        self.assertFalse(lidar_corridor(scan,1.,1_000_000_000,.015,0,config)['clear'])

    def test_lidar_loss_blocks_and_latches(self):
        c=self.controller(); update(c); c.start()
        lane,e,s=inputs(stamp=2_000_000_000,now=2.); s['state']='stale'
        self.assertEqual(c.update(lane,e,s,2.,2_000_000_000)['state'],'PAUSED')
        self.assertFalse(c.requested)

    def test_clock_rewind_faults(self):
        c=self.controller(); update(c); lane,e,s=inputs(stamp=500_000_000,now=2.)
        self.assertEqual(c.update(lane,e,s,2.,500_000_000)['state'],'FAULT')


class ArbitrationTests(unittest.TestCase):
    def test_manual_auto_and_forced_zero_have_one_command_interface(self):
        c=ManualControl(ControlConfig()); c.set_ready(True); c.select_motion('forward')
        self.assertEqual(c.command(),(.04,0))
        c.set_mode('autonomous'); self.assertEqual(c.command(),(0,0))
        self.assertTrue(c.set_automatic(.01,.03,time.monotonic()+.2)); self.assertEqual(c.command(),(.01,.03))
        c.emergency_stop(); self.assertEqual(c.command(),(0,0))
        c.release_estop(); self.assertEqual(c.command(),(0,0))
        c.set_mode('manual'); self.assertEqual(c.command(),(0,0))

    def test_expired_command_zeros_without_camera_thread(self):
        c=ManualControl(ControlConfig()); c.set_ready(True); c.set_mode('autonomous')
        with patch('robot_panel.control.time.monotonic',return_value=1.): c.set_automatic(.01,0,1.1)
        with patch('robot_panel.control.time.monotonic',return_value=1.2): self.assertEqual(c.command(),(0,0))

    def test_invalid_auto_values_rejected(self):
        c=ManualControl(ControlConfig()); c.set_ready(True); c.set_mode('autonomous')
        for v,w in ((.3,0),(.01,3),(math.nan,0),(-.01,0)):
            self.assertFalse(c.set_automatic(v,w,time.monotonic()+1)); self.assertEqual(c.command(),(0,0))

    @patch('robot_panel.command_pump.rospy.is_shutdown',return_value=False)
    def test_pump_expires_auto_lease_without_new_camera_updates(self,_):
        from robot_panel.command_pump import CommandPump
        from test_panel_command_pump import FakePublisher
        with patch('robot_panel.command_pump.rospy.Publisher',FakePublisher):
            c=ManualControl(ControlConfig());c.set_ready(True);c.set_mode('autonomous')
            c.set_automatic(.01,.03,time.monotonic()+.15)
            pump=CommandPump(c,lambda count:(True,'ready'));pump.start()
            time.sleep(.28);pump.stop();pump.join(timeout=1)
            self.assertIn((.01,.03),pump.publisher.messages)
            self.assertEqual(pump.publisher.messages[-4:],[(0.,0.)]*4)

    @patch('robot_panel.command_pump.rospy.is_shutdown',return_value=False)
    def test_emergency_zero_cannot_be_followed_by_old_auto_command(self,_):
        from robot_panel.command_pump import CommandPump
        from test_panel_command_pump import FakePublisher
        with patch('robot_panel.command_pump.rospy.Publisher',FakePublisher):
            c=ManualControl(ControlConfig());c.set_ready(True);c.set_mode('autonomous')
            c.set_automatic(.01,0,time.monotonic()+1)
            pump=CommandPump(c,lambda count:(True,'ready'));pump.start();time.sleep(.12)
            with c.lock:
                c.emergency_stop();pump.zero_now();cut=len(pump.publisher.messages)
            time.sleep(.12);pump.stop();pump.join(timeout=1)
            self.assertTrue(all(value==(0.,0.) for value in pump.publisher.messages[cut:]))


class NavigationUiTests(unittest.TestCase):
    def test_display_cannot_overwrite_teaching_route_worker_command(self):
        from robot_panel.ros_bridge import RosBridge
        from robot_panel.route_trial import RouteTrial
        bridge = RosBridge()
        bridge.navigation.route_trial = RouteTrial(.26, .60, .36, -.02, .795)
        with patch.object(bridge.navigation, 'update', side_effect=AssertionError('display updated control')):
            self.assertEqual(bridge._update_navigation_command({}, {}, {}, None), bridge.navigation.result)

    def test_source_and_debug_controls_do_not_start_motion(self):
        from PyQt5.QtWidgets import QApplication
        from robot_panel.window import PanelWindow
        app=QApplication.instance() or QApplication(['navigation-tests','-platform','offscreen'])
        window=PanelWindow(start_ros=False)
        window.navigation_card.enable.setChecked(True)
        self.assertEqual(window.bridge.control.mode,'autonomous')
        self.assertTrue(window.bridge.image_options().lane_enabled)
        self.assertTrue(window.bridge.image_options().line_perspective)
        self.assertEqual(window.bridge.control.command(),(0,0))
        window.navigation_card.debug.setChecked(True)
        window.lane_card.overlay.setChecked(False)
        self.assertTrue(window.bridge.image_options().navigation_debug)
        self.assertFalse(window.bridge.image_options().show_text)
        self.assertFalse(window.bridge.image_options().lane_overlay)
        window.navigation_card.enable.setChecked(False)
        self.assertEqual(window.bridge.control.mode,'manual')
        self.assertEqual(window.bridge.control.command(),(0,0))
        window.close()

    def test_controller_config_fault_does_not_disable_manual_math(self):
        from PyQt5.QtWidgets import QApplication
        from robot_panel.window import PanelWindow
        app=QApplication.instance() or QApplication(['navigation-tests','-platform','offscreen'])
        window=PanelWindow(start_ros=False)
        window.bridge.navigation=LaneController(path='/missing-controller.json')
        window.navigation_card.enable.setChecked(True)
        self.assertFalse(window.bridge.start_following())
        window.navigation_card.enable.setChecked(False)
        window.bridge.control.set_ready(True)
        self.assertTrue(window.bridge.control.select_motion('forward'))
        self.assertEqual(window.bridge.control.command(),(.04,0))
        window.bridge.control.reset();window.close()


if __name__=='__main__': unittest.main()
