"""Bounded real Qt/ROS lane trials, via the existing sole CommandPump only.

--phase preview never presses Start. --phase drive is one short supervised run.
All faults latch. No automatic retries, world-position controller or teleport.
"""
import argparse
import copy
import json
import math
import pathlib
import sys
import time
import traceback
import threading

import rosgraph
import rospy
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image, LaserScan
from gazebo_msgs.srv import GetModelState
from tf.transformations import euler_from_quaternion
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication

from robot_panel.control import ControlConfig
from robot_panel.window import PanelWindow

parser=argparse.ArgumentParser()
parser.add_argument('--phase',choices=('preview','drive'),default='preview')
parser.add_argument('--name',default='preview_main')
parser.add_argument('--distance',type=float,default=.08)
parser.add_argument('--sim-seconds',type=float,default=20.)
parser.add_argument('--wall-seconds',type=float,default=100.)
parser.add_argument('--fixture',action='store_true')
parser.add_argument('--mapped-route',type=pathlib.Path)
parser.add_argument('--stock-route',action='store_true')
parser.add_argument('--stock-stage',choices=('A','B','continuous','swept_trial'),default='A')
parser.add_argument('--observer-abort',type=pathlib.Path)
parser.add_argument('--reduce-display-load',action='store_true')
parser.add_argument('--localization',action='store_true')
parser.add_argument('--output-root',type=pathlib.Path,default=pathlib.Path(__file__).resolve().parents[1]/'evidence/navigation')
args=parser.parse_args()
if args.mapped_route and not (args.fixture and args.phase=='drive'):
    parser.error('Mapped route requires an explicit isolated drive')
if args.stock_route and (args.fixture or args.mapped_route or args.phase!='drive'):
    parser.error('Stock route is a separate, explicit drive')
geometry = json.loads(args.mapped_route.read_text()) if args.mapped_route else None
teaching = bool(geometry and geometry.get('quarter_turn'))
if args.reduce_display_load and not teaching:
    parser.error('Display load option is for a teaching track trial')
if not .01 <= args.distance <= (1.52 if teaching else .6) or not 1 <= args.sim_seconds <= (113 if teaching else 60):
    raise ValueError('Short trial bounds')
ROOT=pathlib.Path(__file__).resolve().parents[1]
OUT=args.output_root/args.name; OUT.mkdir(parents=True,exist_ok=False)
app=QApplication(sys.argv); app.setQuitOnLastWindowClosed(False)
window=PanelWindow(control_config=ControlConfig(linear_speed_m_s=.01,angular_speed_rad_s=.02))
window.resize(1360,1020); window.show()
report=dict(phase=args.phase,name=args.name,checks={},samples=[],commands=[],events=[], requested_distance_m=args.distance,
    motion_authorized=args.phase=='drive', attempted_starts=0,policy='One bounded trial; no automatic retries')
if args.stock_route:
    report['stock_stage'] = args.stock_stage
window.bridge.event.connect(lambda message,level: report['events'].append([message,level]))
started=time.monotonic(); active_at=None; closing=None; phase_started=None; phase_index=-1; baseline=None
command_sub=None; scan_sub=None; detached=None; captures=[]; ticks=[]
captured_in_motion=False
truth_stop=threading.Event(); truth_thread=None


def monitor_truth():
    # Evaluation-only background reader: never feeds the controller or source gate.
    service=rospy.ServiceProxy('/gazebo/get_model_state',GetModelState)
    while not truth_stop.is_set():
        try:
            state=service('autorace','world'); q=state.pose.orientation
            if state.success:
                report.setdefault('ground_truth',[]).append(dict(wall=time.monotonic(),clock_ns=rospy.Time.now().to_nsec(),
                    x=state.pose.position.x,y=state.pose.position.y,
                    yaw=euler_from_quaternion([q.x,q.y,q.z,q.w])[2]))
        except Exception as error: report.setdefault('truth_errors',[]).append(str(error))
        truth_stop.wait(.2)


def check(name,value):
    report['checks'][name]=bool(value)
    if not value: raise AssertionError(name)


def command(message):
    report['commands'].append(dict(wall=time.monotonic(),ros_ns=rospy.Time.now().to_nsec(),v=message.linear.x,omega=message.angular.z))
    if args.phase=='preview' and (abs(message.linear.x)>1e-9 or abs(message.angular.z)>1e-9):
        window.bridge.emergency_stop()
        report['error']='Nonzero command during preview'


def single_publisher():
    publishers=[node for topic,nodes in rosgraph.Master('/navigation_verification').getSystemState()[0] if topic=='/cmd_vel' for node in nodes]
    report['cmd_vel_publishers']=publishers
    check('single_command_publisher',len(publishers)==1 and publishers[0]==rospy.get_name())


def record_scan(message):
    report.setdefault('raw_scans',[]).append(dict(wall=time.monotonic(), stamp_ns=message.header.stamp.to_nsec(),
        angle_min=message.angle_min, angle_increment=message.angle_increment, range_min=message.range_min,
        range_max=message.range_max, ranges=[r if math.isfinite(r) else str(r) for r in message.ranges]))


def nav(): return window.bridge.navigation_snapshot()


def capture(prefix=''):
    snapshot=window.last_snapshot
    captures.extend([(prefix+'panel.png',window.grab().toImage()),(prefix+'navigation_card.png',window.navigation_card.grab().toImage()),
        (prefix+'lidar.png',window.lidar.grab().toImage())])
    for camera,data in snapshot['images'].items(): captures.append((prefix+camera+'_diagnostic.png',data['image'].copy()))
    if teaching or args.stock_route:
        import cv2
        from cv_bridge import CvBridge

        with window.bridge._lock:
            raw = {name: window.bridge._raw.get(name) for name in ('front','line')}
        for name, sample in raw.items():
            if sample is not None:
                cv2.imwrite(str(OUT/(prefix+name+'_raw.png')),CvBridge().imgmsg_to_cv2(sample[1],'bgr8'))


def select(camera='line',source='bev'):
    window.navigation_card.camera.setCurrentIndex(window.navigation_card.camera.findData(camera))
    window.navigation_card.source.setCurrentIndex(window.navigation_card.source.findData(source))
    window.navigation_card.enable.setChecked(True)


def detach():
    global detached
    detached=next(s for s in window.bridge._subscribers if s.resolved_name=='/camera_line/image')
    detached.unregister()


def restore():
    global detached
    if detached is not None:
        window.bridge._subscribers.remove(detached)
        window.bridge._subscribers.append(rospy.Subscriber('/camera_line/image',Image,window.bridge._receive,
            callback_args='line',queue_size=1,buff_size=2**23))
        detached=None


phases=[]
def add(name,enter,verify,seconds=2.): phases.append((name,enter,verify,seconds))
add('ready_preview',lambda:(select(),window.navigation_card.debug.setChecked(True),window.object_card.enable.setChecked(True)),
    lambda:(check('ready_with_real_lanes',nav()['can_start']), check('preview_zero_actual_command',window.bridge.control.command()==(0.,0.)),capture()),4.)
for camera,source in (('line','original'),('front','original'),('front','bev')):
    add(camera+'_'+source,lambda c=camera,s=source:select(c,s),
        lambda c=camera,s=source:(check(c+'_'+s+'_no_drive',not nav()['can_start'] and not nav()['following']),
        check(c+'_'+s+'_selected',nav()['camera']==c and nav()['source']==s)))
add('restored',select,lambda:check('verified_source_recovers_ready',nav()['can_start']),3.)
add('lost_camera',detach,lambda:(check('lost_camera_zero',nav()['v']==0 and not nav()['following']),
    check('lost_camera_state',nav()['state'] in ('LOST_LANE','PAUSED'))),1.5)
add('camera_return',restore,lambda:check('no_automatic_resume',nav()['can_start'] and not nav()['following']),3.)
add('manual_switch',lambda:window.mode_selector.setCurrentIndex(0),lambda:check('manual_restored_zero',window.bridge.control.mode=='manual' and window.bridge.control.command()==(0,0)))
add('estop',lambda:window.estop_button.click(),lambda:check('estop_zero',window.bridge.control.snapshot()['estop'] and window.bridge.control.command()==(0,0)),.5)


def stop(reason=None):
    global closing
    if closing is not None: return
    if reason: report['error']=reason
    if not captures and window.last_snapshot:
        capture()
    window.bridge.stop_following(); window.bridge.emergency_stop(); restore()
    report['final_encoder']=window.bridge.encoder_snapshot()
    report['final_navigation']=nav()
    report['stop_reason']=reason or report.get('drive_stop_reason','Test complete')
    closing=time.monotonic(); window.close()


def tick():
    global baseline,command_sub,scan_sub,phase_index,phase_started,active_at,truth_thread,captured_in_motion
    now=time.monotonic(); ticks.append(now)
    try:
        if closing is not None:
            if not window.bridge.isRunning(): timer.stop(); app.quit()
            return
        if report.get('error'): raise RuntimeError(report['error'])
        if args.observer_abort and args.observer_abort.is_file():
            raise RuntimeError(args.observer_abort.read_text(encoding='utf-8'))
        if now-started>args.wall_seconds: raise TimeoutError('Bounded wall-time trial expired')
        snapshot=window.last_snapshot
        if baseline is None:
            if args.stock_route and snapshot:
                status=window.bridge.encoder_snapshot()
                report['preparation_status']=dict(encoder_state=status['state'], encoder_reason=status['reason'],
                    health={name: h['state'] for name,h in snapshot['health'].items()})
            if not snapshot or not all(h['state']=='live' and h['count']>=4 for h in snapshot['health'].values()): return
            encoder=window.bridge.encoder_snapshot()
            if encoder['state']!='active' or not window.bridge.control.ready: return
            if args.stock_route and not encoder['stationary']: return
            single_publisher()
            if args.fixture:
                check('isolated_fixture',rospy.get_param('/navigation_fixture',False) is True)
                if not args.mapped_route:
                    truth_thread=threading.Thread(target=monitor_truth,daemon=True);truth_thread.start()
            command_sub=rospy.Subscriber('/cmd_vel',Twist,command,queue_size=200)
            if args.stock_route:
                scan_sub=rospy.Subscriber('/scan',LaserScan,record_scan,queue_size=3)
            baseline=dict(encoder=copy.deepcopy(encoder),wall=now,clock_ns=rospy.Time.now().to_nsec())
            report['baseline']=baseline
            if args.stock_route:
                window.estop_button.click()
                check('pre_drive_estop_zero',window.bridge.control.estop and window.bridge.control.command()==(0.,0.))
                window.release_estop_button.click()
                check('release_stays_zero',not window.bridge.control.estop and window.bridge.control.command()==(0.,0.))
                window.navigation_card.original_stage.setCurrentIndex(window.navigation_card.original_stage.findData(args.stock_stage))
                window.navigation_card.original_arm.click()
                report['stock_arm_event']=window.events.toPlainText().splitlines()[-1]
                check('stock_route_armed',window.bridge.navigation.route_trial is not None)
                window.bridge.set_navigation_debug(False)
            else:
                select();window.navigation_card.debug.setChecked(True);window.object_card.enable.setChecked(True)
            if args.mapped_route:
                from robot_panel.route_trial import RouteTrial
                if teaching:
                    check('teaching_world', rospy.get_param('/lab1_teaching_track',False) is True)
                    check('start_pose_wheel_origin', encoder['stationary'] and abs(encoder['x']) < .01 and
                          abs(encoder['y']) < .01 and abs(encoder['heading_deg']) < 2)
                route=RouteTrial(geometry['curve_start_x_m'],geometry['radius_m'],geometry['lane_width_m'],
                                 geometry['initial_robot'][1],geometry.get('control_y_m'))
                check('mapped_route_armed',window.bridge.arm_isolated_route(route))
                report['mapped_route']=geometry
            if args.localization:window.localization_card.enable.setChecked(True)
            phase_index=0;phase_started=now
            if args.phase=='preview': phases[0][1]()
            return
        encoder=window.bridge.encoder_snapshot()
        observation=nav()
        report['samples'].append(dict(wall=now,clock_ns=rospy.Time.now().to_nsec(),encoder=encoder,navigation=copy.deepcopy(observation),
            command=window.bridge.control.command(),lane=copy.deepcopy(snapshot.get('lane')),lidar_state=snapshot['lidar']['state']))
        if args.stock_route:
            objects=snapshot.get('objects',{})
            report['samples'][-1]['front_signal']=dict(stamp_ns=objects.get('stamp_ns'), arrived=objects.get('arrived'),
                lights=[o for o in objects.get('objects',[]) if o.get('type')=='TRAFFIC_LIGHT'])
        if args.phase=='preview':
            name,enter,verify,duration=phases[phase_index]
            if now-phase_started<duration:return
            verify();print('passed',name,flush=True)
            phase_index+=1
            if phase_index==len(phases):stop();return
            phase_started=now;phases[phase_index][1]()
            return
        if active_at is None:
            light_ready = True
            if teaching:
                objects = snapshot.get('objects',{})
                lights = window.bridge.mission._fresh_objects(objects, now, rospy.Time.now().to_nsec())
                light_ready = window.bridge.mission._signal(lights, 'TRAFFIC_LIGHT')=='green'
            if not observation['can_start'] or not light_ready:
                if now-phase_started>(34 if args.stock_route else 26 if teaching else 15):
                    raise RuntimeError('Pre-drive gate: '+(observation['reason'] if light_ready else 'no confirmed green'))
                return
            single_publisher()
            report['pre_drive']=copy.deepcopy(observation)
            if teaching:
                check('green_observed_at_start',light_ready)
                if args.reduce_display_load:
                    window.object_card.enable.setChecked(False)
                    window.bridge.set_navigation_debug(False)
                    report['load_mode']='After green confirmation: object recognition and navigation video overlay off; lane, cameras and safety active'
            report['drive_baseline']=dict(encoder=encoder,clock_ns=rospy.Time.now().to_nsec(),wall=now)
            # Exactly the same explicit action used by an operator in the panel.
            # The worker may publish READY between GUI refresh and this timer.
            # Present the SAME current state before clicking a disabled button.
            window._sync_control()
            check('start_button_enabled',window.navigation_card.start.isEnabled())
            window.navigation_card.start.click(); report['attempted_starts']+=1
            check('explicit_start_accepted',nav()['following'])
            active_at=now;print('following started',observation['lateral_error_m'],flush=True)
            return
        path=encoder['path_m']-report['drive_baseline']['encoder']['path_m']
        sim_elapsed=(rospy.Time.now().to_nsec()-report['drive_baseline']['clock_ns'])*1e-9
        if args.stock_route and path>=.10 and observation['following'] and not captured_in_motion:
            capture('moving_')
            captured_in_motion=True
        if (teaching or args.stock_route) and observation['state']=='ROUTE_COMPLETE':
            report.update(travelled_m=path, drive_sim_seconds=sim_elapsed, drive_stop_reason=observation['reason'])
            minimum_path = {'A':.215,'B':.36,'continuous':.23,'swept_trial':.28}[args.stock_stage] if args.stock_route else 1.15
            check('autonomous_control_area',path > minimum_path and
                  window.bridge.control.command()==(0.,0.))
            if args.stock_stage in ('continuous','swept_trial'):
                sections = {row['navigation'].get('route_section') for row in report['samples']
                            if row['navigation']['following']}
                check('automatic_section_transition', {'Стартовая прямая','Перед светофором'} <= sections)
                check('passes_experiment_boundary', any(
                    row['navigation'].get('route_progress_m',0.)>.241 and row['navigation']['following']
                    for row in report['samples']))
                check('single_start', report['attempted_starts']==1)
            if args.stock_stage=='swept_trial':
                check('verified_swept_volume_used', any(
                    row['navigation'].get('lidar',{}).get('mode')=='VERIFIED_SWEPT_VOLUME'
                    and row['navigation']['following'] for row in report['samples']))
            capture();stop();return
        if observation['state']!='FOLLOWING' and not (
                args.stock_route and args.stock_stage in ('continuous','swept_trial') and observation['state']=='WAIT_SIGNAL'
                and window.bridge.navigation.requested):
            reason=observation.get('route_stop_reason') or observation['reason']
            report['drive_stop_reason']=reason
            capture();stop('Controller stopped: '+reason);return
        if path>=args.distance or sim_elapsed>=args.sim_seconds:
            if teaching or args.stock_route:
                raise RuntimeError('Bounded route trial ended before the control area')
            report['drive_stop_reason']='Reached bounded test distance/time'
            report['travelled_m']=path;report['drive_sim_seconds']=sim_elapsed
            check('some_forward_progress',path>.01)
            if args.mapped_route:
                check('target_distance_reached', path >= args.distance)
            check('own_encoder_healthy',encoder['state']=='active' and encoder['errors']==0)
            check('positive_drive_commands',any(row['v']>0 for row in report['commands']))
            capture();window.navigation_card.stop.click()
            check('operator_stop_zero',window.bridge.control.command()==(0,0));stop()
    except Exception: stop(traceback.format_exc())


timer=QTimer();timer.timeout.connect(tick);timer.start(100)
app.exec_()
truth_stop.set()
if truth_thread is not None:truth_thread.join(timeout=2)
if command_sub is not None:command_sub.unregister()
if scan_sub is not None:scan_sub.unregister()
for name,image in captures:image.save(str(OUT/name))
report['gui_max_gap_s']=max((b-a for a,b in zip(ticks,ticks[1:])),default=0)
if args.stock_route or teaching:
    report['navigation_timing'] = list(window.bridge.stock_timing)
    report['camera_received'] = list(window.bridge.stock_camera_received)
    report['encoder_timing'] = list(window.bridge.encoder_timing_trace)
report['localization']=window.bridge.localization.diagnostic() if args.localization else None
report['success']=not report.get('error') and all(report['checks'].values())
(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report.get(k) for k in ('success','checks','error','drive_stop_reason','travelled_m','drive_sim_seconds')},indent=2))
sys.exit(0 if report['success'] else 1)
