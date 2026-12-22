"""One small real sign-of-correction experiment, using panel buttons only.

First the manual publisher turns right by 0.025 encoder radians in place. Then
the lane controller gets one explicit Start, up to 4cm / 6 simulation seconds.
No world pose enters this test controller. The measured error is the forward
reference-section error, not a claimed side translation of the robot base.
"""
import json
import math
import pathlib
import sys
import time
import traceback
import argparse
import rosgraph
import rospy
from geometry_msgs.msg import Twist
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication
from robot_panel.control import ControlConfig
from robot_panel.lane_controller import lidar_corridor
from robot_panel.window import PanelWindow

parser=argparse.ArgumentParser();parser.add_argument('--return-distance',type=float,default=0.);args=parser.parse_args()
if not 0 <= args.return_distance <= .1:raise ValueError('Manual return is limited to 10cm')
ROOT=pathlib.Path(__file__).resolve().parents[1];OUT=ROOT/'evidence/navigation/correction_main';OUT.mkdir(parents=True,exist_ok=True)
app=QApplication(sys.argv);app.setQuitOnLastWindowClosed(False)
window=PanelWindow(control_config=ControlConfig(linear_speed_m_s=.01,angular_speed_rad_s=.02))
window.resize(1360,1020);window.show()
report=dict(checks={},samples=[],commands=[],events=[],yaw_target_rad=-.025,attempted_starts=0,
    error_definition='Metric centre error at forward BEV reference section; initial error induced by small manual yaw')
window.bridge.event.connect(lambda message,level:report['events'].append([message,level]))
started=time.monotonic();stage=0;stage_at=started;closing=None;baseline=None;drive=None;sub=None;captures=[];return_start=None


def check(name,value):
    report['checks'][name]=bool(value)
    if not value:raise AssertionError(name)


def stop(error=None):
    global closing
    if closing is not None:return
    if error:report['error']=error
    window.bridge.stop_following();window.bridge.emergency_stop()
    report['final_encoder']=window.bridge.encoder_snapshot()
    report['stop_reason']=error or 'Bounded correction trial complete'
    closing=time.monotonic();window.close()


def tick():
    global stage,stage_at,baseline,drive,sub,return_start
    now=time.monotonic()
    try:
        if closing is not None:
            if not window.bridge.isRunning():timer.stop();app.quit()
            return
        if now-started>80:raise TimeoutError('Bounded correction trial timeout')
        snapshot=window.last_snapshot
        if not snapshot or not snapshot['initialized']:return
        encoder=window.bridge.encoder_snapshot();nav=window.bridge.navigation_snapshot()
        report['samples'].append(dict(wall=now,clock_ns=rospy.Time.now().to_nsec(),stage=stage,encoder=encoder,navigation=nav,
            lane=copy_lane(snapshot.get('lane')),command=window.bridge.control.command()))
        if stage==0:
            if not all(h['state']=='live' for h in snapshot['health'].values()) or encoder['state']!='active' or not window.bridge.control.ready:return
            pubs=[node for topic,nodes in rosgraph.Master('/correction_trial').getSystemState()[0] if topic=='/cmd_vel' for node in nodes]
            check('single_publisher',pubs==[rospy.get_name()])
            sub=rospy.Subscriber('/cmd_vel',Twist,lambda msg:report['commands'].append([time.monotonic(),rospy.Time.now().to_nsec(),msg.linear.x,msg.angular.z]),queue_size=100)
            window.navigation_card.debug.setChecked(True)
            if args.return_distance:
                return_start=encoder['path_m'];report['return_initial_encoder']=encoder
                reverse=dict(snapshot['lidar'],safety_points=[[-x,y] for x,y in snapshot['lidar']['safety_points']])
                check('manual_return_initial_corridor_clear',lidar_corridor(reverse,now,rospy.Time.now().to_nsec(),.01,0,window.bridge.navigation.config)['clear'])
                window._sync_control();check('manual_return_button_enabled',window.motion_buttons['backward'].isEnabled())
                window.motion_buttons['backward'].click();stage=-1;stage_at=now
            else:
                window.navigation_card.enable.setChecked(True);window.object_card.enable.setChecked(True)
                stage=1;stage_at=now
        elif stage==-1:
            reverse=dict(snapshot['lidar'],safety_points=[[-x,y] for x,y in snapshot['lidar']['safety_points']])
            protection=lidar_corridor(reverse,now,rospy.Time.now().to_nsec(),.01,0,window.bridge.navigation.config)
            check('manual_return_rear_corridor_clear',protection['clear'])
            check('manual_return_encoder_healthy',encoder['state']=='active')
            if encoder['path_m']-return_start>=args.return_distance:
                report['manual_return_path_m']=encoder['path_m']-return_start
                window.navigation_card.stop.click();stage=-2;stage_at=now
            elif now-stage_at>30:raise TimeoutError('Manual return bounded timeout')
        elif stage==-2 and now-stage_at>.8:
            check('manual_return_stopped',window.bridge.control.command()==(0,0))
            window.navigation_card.enable.setChecked(True);window.object_card.enable.setChecked(True)
            stage=1;stage_at=now
        elif stage==1 and nav['can_start']:
            check('initial_clear_corridor',nav['lidar']['clear'])
            baseline=encoder;report['baseline']=baseline
            window.mode_selector.setCurrentIndex(0);window._sync_control()
            check('manual_turn_button_enabled',window.turn_buttons['right'].isEnabled())
            window.turn_buttons['right'].click();stage=2;stage_at=now
        elif stage==2:
            check('manual_turn_encoder_healthy',encoder['state']=='active')
            protection=lidar_corridor(snapshot['lidar'],now,rospy.Time.now().to_nsec(),0,-.02,window.bridge.navigation.config)
            check('manual_turn_corridor_clear',protection['clear'])
            yaw=math.radians(encoder['heading_deg']-baseline['heading_deg'])
            if yaw<=-.025:
                window.turn_buttons['straight'].click();report['manual_yaw_rad']=yaw
                stage=3;stage_at=now
            elif now-stage_at>8:raise TimeoutError('Small manual yaw did not complete')
        elif stage==3 and now-stage_at>1.:
            check('manual_turn_stopped',window.bridge.control.command()==(0,0))
            window.navigation_card.enable.setChecked(True);stage=4;stage_at=now
        elif stage==4 and nav['can_start']:
            check('positive_corrective_omega_after_right_yaw',nav['virtual_omega']>0)
            check('positive_reference_error_after_right_yaw',nav['lateral_error_m']>.003)
            report['initial_error_m']=nav['lateral_error_m'];report['initial_navigation']=nav
            window._sync_control();check('start_button_enabled',window.navigation_card.start.isEnabled())
            window.navigation_card.start.click();report['attempted_starts']+=1
            check('explicit_start_accepted',window.bridge.navigation_snapshot()['following'])
            drive=dict(path_m=encoder['path_m'],clock_ns=rospy.Time.now().to_nsec(),wall=now)
            captures.append(('before_line.png',snapshot['images']['line']['image'].copy()))
            stage=5;stage_at=now
        elif stage==5:
            if nav['state']!='FOLLOWING':raise RuntimeError('Controller stopped: '+nav['reason'])
            path=encoder['path_m']-drive['path_m'];elapsed=(rospy.Time.now().to_nsec()-drive['clock_ns'])*1e-9
            if path>=.04 or elapsed>=6.:
                report['travelled_m']=path;report['drive_sim_seconds']=elapsed
                recent=[abs(row['navigation']['lateral_error_m']) for row in report['samples'][-8:] if row['navigation'].get('lateral_error_m') is not None]
                report['final_mean_abs_error_m']=sum(recent)/len(recent)
                check('reference_error_reduced_by_half',report['final_mean_abs_error_m']<.5*abs(report['initial_error_m']))
                check('actual_left_correction_published',any(row[3]>0 for row in report['commands']))
                captures.extend([('after_line.png',snapshot['images']['line']['image'].copy()),('panel.png',window.grab().toImage()),
                    ('navigation_card.png',window.navigation_card.grab().toImage())])
                stop()
    except Exception:stop(traceback.format_exc())


def copy_lane(lane):
    if lane is None:return None
    return {key:lane.get(key) for key in ('state','stamp_ns','arrived','source_version','offset_px','direction_deg','quality')}


timer=QTimer();timer.timeout.connect(tick);timer.start(100);app.exec_()
if sub is not None:sub.unregister()
for name,image in captures:image.save(str(OUT/name))
report['success']=not report.get('error') and all(report['checks'].values())
(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report.get(k) for k in ('success','checks','error','initial_error_m','final_mean_abs_error_m','travelled_m')},indent=2))
sys.exit(0 if report['success'] else 1)
