"""Safety and stage contracts; synthetic inputs here are not route evidence."""
import copy
import math
import time
import unittest
from robot_panel.autorace_mission import MissionConfig,MissionController,CrossingWaitGuard


class MissionTests(unittest.TestCase):
    def setUp(self):
        self.c=MissionController();self.c.prepare();self.c.start()
        self.t=10.;self.path=0.;self.rev=0;self.stationary=True
        self.nav=dict(state='READY',following=False,can_start=True,quality=.9,region={'type':'STRAIGHT'},lidar={'clear':True})
        self.loc=dict(state='WAITING_FOR_LANDMARK',corrected_pose=[.8,-1.747,0],position_sigma_m=.15,heading_sigma_deg=6,zone='main_start_light')

    def step(self,color='green',advance=.15,**kwargs):
        self.t+=advance;stamp=int(self.t*1e9)
        enc=dict(state='active',age_s=0,stamp_ns=stamp,revision=self.rev,path_m=self.path,x=self.path,y=0,heading_deg=0,stationary=self.stationary)
        obs=dict(stamp_ns=stamp,arrived=self.t,objects=[dict(type='TRAFFIC_LIGHT',state=color,quality=.95,validity='detected',consecutive_frames=5,track_id=1)])
        obs.update(kwargs.pop('observation',{}))
        nav=dict(self.nav,valid_until=self.t+.35)
        return self.c.update(nav,enc,obs,self.loc,self.t,stamp,kwargs.get('ready',True),kwargs.get('estop',False))

    def launch(self):
        for _ in range(3):r=self.step()
        self.assertEqual(r['intent'],'lane');self.nav.update(state='FOLLOWING',following=True,can_start=False)
        return r

    def test_no_start_no_motion(self):
        self.c.prepare()
        for _ in range(5):self.assertEqual(self.step()['intent'],'zero')

    def test_red_yellow_unknown_missing_stale_never_authorize(self):
        for color in ('red','yellow','unknown'):
            for _ in range(4):self.assertEqual(self.step(color)['intent'],'zero')
        for patch in ({'objects':[]},{'arrived':0},{'stamp_ns':1},
                      {'objects':[dict(type='TRAFFIC_LIGHT',state='green',quality=1,validity='ambiguous',consecutive_frames=10)]}):
            for _ in range(4):self.assertEqual(self.step(observation=patch)['intent'],'zero')

    def test_reused_or_too_close_frames_do_not_confirm(self):
        stamp=int((self.t+.15)*1e9)
        for _ in range(5):self.assertEqual(self.step(advance=.01,observation={'stamp_ns':stamp})['intent'],'zero')
        self.assertEqual(self.c.green_count,1)

    def test_three_green_frames_then_existing_lane_intent(self):self.launch()

    def test_different_housings_do_not_accumulate_green_confirmation(self):
        for i in range(6):
            objects=[dict(type='TRAFFIC_LIGHT',state='green',quality=1,validity='detected',consecutive_frames=5,track_id=i)]
            self.assertEqual(self.step(observation={'objects':objects})['intent'],'zero')

    def test_planned_red_stop_requires_new_green_frames(self):
        self.launch();self.assertEqual(self.step('red')['intent'],'zero')
        self.nav.update(state='PAUSED',following=False,can_start=True)
        for _ in range(2):self.assertEqual(self.step()['intent'],'zero')
        self.assertEqual(self.step()['intent'],'lane')

    def test_signal_passed_only_after_relative_path_boundary(self):
        self.launch();self.path=.11
        self.assertEqual(self.step(observation={'objects':[]})['intent'],'lane')

    def test_unknown_light_and_lane_fault_cannot_auto_resume(self):
        self.launch();self.nav.update(state='FAULT',following=False,can_start=False,reason='bad encoder')
        self.assertEqual(self.step('unknown')['state'],'FAULT')
        self.nav.update(state='READY',can_start=True)
        self.assertEqual(self.step()['intent'],'zero');self.assertFalse(self.c.start())

    def test_lane_loss_latches_even_after_quality_recovers(self):
        self.launch();self.path=.11;self.nav.update(state='LOST_LANE',following=False,can_start=False,reason='Q low')
        self.assertEqual(self.step()['state'],'PAUSED');self.nav.update(state='READY',can_start=True)
        self.assertEqual(self.step()['intent'],'zero')

    def test_prefix_stops_before_unavailable_bend_and_waits_real_rest(self):
        self.launch();self.path=.201;self.stationary=False
        self.nav['curve_geometry'] = dict(state='tight_curve', quality=1.0)
        self.assertEqual(self.step()['state'],'STOPPING');self.assertNotIn('initial_straight',self.c.completed)
        self.stationary=True;r=self.step()
        self.assertEqual(r['stage'],'first_curve');self.assertEqual(r['state'],'PAUSED')
        self.assertEqual(r['completed'],['start_light','initial_straight']);self.assertFalse(r['finish'])
        self.assertFalse(self.c.start());self.assertEqual(self.step()['intent'],'zero')

    def test_offline_intersection_handoff_always_requests_zero(self):
        # Simulate a future verified exit. The current mission cannot set it.
        self.c.index = 3
        self.c.completed = ['start_light', 'initial_straight', 'first_curve']
        self.loc['corrected_pose'] = [1.75, -1.35, math.pi/2]
        for side in ('LEFT', 'RIGHT'):
            stamp = round((self.t+.15)*1e9)
            sign = dict(type=side, quality=.95, validity='detected_position_unknown',
                        direction_frames=3, stamp_ns=stamp)
            result = self.step(observation=dict(stamp_ns=stamp, objects=[sign]))
            self.assertEqual(result['state'], 'APPROACH_INTERSECTION')
            self.assertEqual(result['intersection_direction'], side)
            self.assertEqual(result['intent'], 'zero')
            self.assertNotIn('intersection', result['completed'])
            self.assertFalse(result['full_route_ready'])
        self.assertIsNone(self.step(observation=dict(arrived=0, objects=[sign]))['intersection_direction'])
        self.assertFalse(self.c.start())
        self.assertEqual(self.step(estop=True)['state'], 'EMERGENCY_STOP')

    def test_offline_intersection_rejects_unverified_exit_and_blockers(self):
        for blocker in ('curve', 'pose', 'lane', 'lidar', 'stationary', 'ready'):
            with self.subTest(blocker=blocker):
                self.setUp()
                self.c.index = 3
                self.c.completed = [] if blocker == 'curve' else ['first_curve']
                if blocker != 'pose':
                    self.loc['corrected_pose'] = [1.75, -1.35, math.pi/2]
                if blocker == 'lane':
                    self.nav['quality'] = .64
                if blocker == 'lidar':
                    self.nav['lidar']['clear'] = False
                self.stationary = blocker != 'stationary'
                result = self.step(ready=blocker != 'ready')
                self.assertEqual(result['state'], 'PAUSED')
                self.assertEqual(result['intent'], 'zero')

    def test_estop_latches_and_prepare_is_required(self):
        self.launch();self.assertEqual(self.step(estop=True)['state'],'EMERGENCY_STOP')
        self.assertEqual(self.step()['intent'],'zero');self.assertFalse(self.c.start())

    def test_revision_clock_ready_and_sigma_failures(self):
        for kind in ('revision','clock','ready','sigma','heading','ambiguous'):
            self.setUp();self.launch()
            if kind=='revision':self.rev=1
            if kind=='clock':self.t=1
            if kind=='sigma':self.loc['position_sigma_m']=.251
            if kind=='heading':self.loc['heading_sigma_deg']=10.1
            if kind=='ambiguous':self.loc['state']='AMBIGUOUS'
            r=self.step(ready=kind!='ready')
            self.assertIn(r['state'],('FAULT','PAUSED','LOST_LOCALIZATION'));self.assertEqual(r['intent'],'zero')

    def test_stop_disables_mission_and_cannot_resume(self):
        self.launch();self.c.stop();r=self.step();self.assertFalse(r['enabled']);self.assertEqual(r['intent'],'zero');self.assertFalse(self.c.start())

    def test_prefix_time_limit_is_not_a_success_transition(self):
        self.launch();self.t+=36;r=self.step()
        self.assertEqual(r['state'],'PAUSED');self.assertNotIn('initial_straight',r['completed']);self.assertFalse(r['finish'])

    def test_config_cannot_enable_stub_or_raise_limit(self):
        for change in ('ready','stub','path','nan','short_dwell'):
            d=copy.deepcopy(self.c.config.data)
            if change=='ready':d['full_route_ready']=True
            if change=='stub':d['stages'][2]['validated']=True
            if change=='path':d['limits']['maximum_prefix_path_m']=.3
            if change=='nan':d['limits']['source_age_s']=math.nan
            if change=='short_dwell':d['limits']['stop_dwell_s']=2
            with self.assertRaises(ValueError):MissionConfig(d)

    def test_config_rejects_wrong_route_order_and_disabled_prefix(self):
        d=copy.deepcopy(self.c.config.data);d['stages'][3],d['stages'][5]=d['stages'][5],d['stages'][3]
        with self.assertRaises(ValueError):MissionConfig(d)
        d=copy.deepcopy(self.c.config.data);d['stages'][1]['validated']=False
        with self.assertRaises(ValueError):MissionConfig(d)

    def test_stop_barrier_guard_requires_all_conditions_and_ros_dwell(self):
        g=CrossingWaitGuard()
        args=[True,True,True,True,'open',True,True]
        self.assertFalse(g.update(1,*args));self.assertFalse(g.update(3.9,*args));self.assertTrue(g.update(4,*args))
        for index,bad in ((0,False),(1,False),(2,False),(3,False),(4,'closed'),(4,'unknown'),(5,False),(6,False)):
            a=args.copy();a[index]=bad
            self.assertFalse(g.update(5,*a))
        self.assertFalse(g.update(.5,*args))

    def test_bridge_mission_arbitration_and_manual_release(self):
        from robot_panel.ros_bridge import RosBridge
        b=RosBridge();b.control.ready=True;b.mission.prepare();b.control.set_mode('autonomous')
        self.assertFalse(b.start_following());b.set_navigation_options(False)
        self.assertEqual(b.control.mode,'autonomous');self.assertTrue(b.mission.enabled)
        b.emergency_stop();self.assertEqual(b.mission.state,'EMERGENCY_STOP');b.release_emergency_stop()
        self.assertFalse(b.start_mission());self.assertEqual(b.control.command(),(0,0))
        b.stop_mission();self.assertFalse(b.mission.enabled);self.assertEqual(b.control.mode,'manual')

    def test_pump_front_camera_gate_latches_wait_and_does_not_resume(self):
        from robot_panel.ros_bridge import RosBridge
        from unittest.mock import patch
        b=RosBridge();now=time.monotonic();b.control.ready=True;b.control.set_mode('autonomous')
        b.navigation.configure(True);b.mission.prepare();b.mission.start()
        b._raw={'scan':(1,None,now),'line':(1,None,now),'front':(1,None,now-1)}
        b._navigation_publishers_ok=True;b._navigation_publishers_checked=now
        with patch.object(b,'_basic_control_gate',return_value=(True,'ready')),patch.object(b,'encoder_snapshot',return_value={'state':'active','age_s':0}):
            self.assertFalse(b._control_gate(1)[0]);self.assertEqual(b.mission.state,'PAUSED')
            b._raw['front']=(2,None,time.monotonic());self.assertTrue(b._control_gate(1)[0])
        self.assertEqual(b.mission.state,'PAUSED');self.assertFalse(b.mission.pending_start);self.assertEqual(b.control.command(),(0,0))

    def test_pump_expired_mission_decision_revokes_otherwise_valid_lane_command(self):
        from robot_panel.ros_bridge import RosBridge
        from unittest.mock import patch
        b=RosBridge();now=time.monotonic();b.control.ready=True;b.control.set_mode('autonomous')
        b.navigation.configure(True);b.mission.prepare();b.mission.intent='lane';b.mission.valid_until=now-.1
        b.control.set_automatic(.015,0,now+1)
        b._raw={k:(1,None,now) for k in ('scan','line','front')}
        b._navigation_publishers_ok=True;b._navigation_publishers_checked=now
        with patch.object(b,'_basic_control_gate',return_value=(True,'ready')),patch.object(b,'encoder_snapshot',return_value={'state':'active','age_s':0}):b._control_gate(1)
        self.assertEqual(b.mission.state,'PAUSED');self.assertEqual(b.control.command(),(0,0))


if __name__=='__main__':unittest.main()
