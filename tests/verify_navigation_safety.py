"""Physical obstacle and live sensor-loss stops in the isolated fixture ONLY.

Every resumption is a separate explicit UI Start action. No synthetic camera
frame is used. The only publisher is the existing panel CommandPump.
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
from gazebo_msgs.srv import SpawnModel, DeleteModel, GetModelState
from geometry_msgs.msg import Pose, Twist
from sensor_msgs.msg import Image
from tf.transformations import euler_from_quaternion
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication
from robot_panel.control import ControlConfig
from robot_panel.window import PanelWindow

parser=argparse.ArgumentParser();parser.add_argument('--main',action='store_true');parser.add_argument('--name');parser.add_argument('--estop-only',action='store_true');parser.add_argument('--localization',action='store_true')
parser.add_argument('--output-root',type=pathlib.Path,default=pathlib.Path(__file__).resolve().parents[1]/'evidence/navigation');args=parser.parse_args()
ROOT=pathlib.Path(__file__).resolve().parents[1]; OUT=args.output_root/(args.name or ('safety_main' if args.main else 'safety_fixture')); OUT.mkdir(parents=True,exist_ok=False)
app=QApplication(sys.argv);app.setQuitOnLastWindowClosed(False)
window=PanelWindow(control_config=ControlConfig(linear_speed_m_s=0,angular_speed_rad_s=0))
window.resize(1360,1020);window.show()
report=dict(checks={},commands=[],samples=[],events=[],test_scene='ordinary mission with temporary owned obstacle' if args.main else 'isolated physical road and obstacle',attempted_starts=0)
window.bridge.event.connect(lambda text,level:report['events'].append([text,level]))
started=time.monotonic();stage=0;stage_at=started;closing=None;sub=None;detached=None;spawned=False;captures=[]


def check(name,value):
    report['checks'][name]=bool(value)
    if not value:raise AssertionError(name)


def start():
    window._sync_control()
    check('start_button_enabled',window.navigation_card.start.isEnabled())
    window.navigation_card.start.click();report['attempted_starts']+=1
    check('explicit_start_accepted',window.bridge.navigation_snapshot()['following'])


def command(message):
    now=time.monotonic()
    report['commands'].append([now,message.linear.x,message.angular.z])
    if args.estop_only and message.linear.x>0 and not report.get('estop_trigger_wall'):
        report['estop_trigger_wall']=now
        report['estop_entrypoint']='RosBridge.emergency_stop, same handler as the GUI button'
        window.bridge.emergency_stop()
    elif report.get('estop_trigger_wall') and message.linear.x==0 and message.angular.z==0:
        report.setdefault('first_zero_after_estop',now)


def obstacle():
    global spawned
    # Ground truth is used to PLACE a test obstacle only, never to control motion.
    state=rospy.ServiceProxy('/gazebo/get_model_state',GetModelState)('autorace','world')
    q=state.pose.orientation;yaw=euler_from_quaternion([q.x,q.y,q.z,q.w])[2]
    pose=Pose();pose.orientation.w=1
    pose.position.x=state.pose.position.x+.23*math.cos(yaw);pose.position.y=state.pose.position.y+.23*math.sin(yaw);pose.position.z=.15
    # Laser plane is ~0.182m above ground. The first 0.16m block was
    # physically BELOW that plane; this narrow tall post tests the laser itself
    # while leaving both lane markings visible to the camera.
    xml='<sdf version="1.6"><model name="navigation_test_obstacle"><static>true</static><link name="box"><collision name="box"><geometry><box><size>.04 .025 .30</size></box></geometry></collision><visual name="box"><geometry><box><size>.04 .025 .30</size></box></geometry><material><ambient>.8 .2 .2 1</ambient><diffuse>.8 .2 .2 1</diffuse></material></visual></link></model></sdf>'
    result=rospy.ServiceProxy('/gazebo/spawn_sdf_model',SpawnModel)('navigation_test_obstacle',xml,'',pose,'world')
    check('physical_obstacle_spawned',result.success);spawned=True
    report['obstacle_pose']=[pose.position.x,pose.position.y,pose.position.z]


def remove_obstacle():
    global spawned
    if spawned:
        rospy.ServiceProxy('/gazebo/delete_model',DeleteModel)('navigation_test_obstacle');spawned=False


def restore():
    global detached
    if detached is not None:
        window.bridge._subscribers.remove(detached)
        window.bridge._subscribers.append(rospy.Subscriber('/camera_line/image',Image,window.bridge._receive,callback_args='line',queue_size=1,buff_size=2**23))
        detached=None


def stop(error=None):
    global closing
    if closing is not None:return
    if error:report['error']=error
    window.bridge.stop_following();window.bridge.emergency_stop()
    report['final_encoder']=window.bridge.encoder_snapshot()
    report['loop_timings_s']=list(window.bridge.loop_timings)
    remove_obstacle();restore();closing=time.monotonic();window.close()


def tick():
    global stage,stage_at,sub,detached
    now=time.monotonic()
    try:
        if closing is not None:
            if not window.bridge.isRunning():timer.stop();app.quit()
            return
        if now-started>90:raise TimeoutError('Safety trial bounded timeout')
        snapshot=window.last_snapshot
        if snapshot is None:return
        nav=window.bridge.navigation_snapshot()
        report['samples'].append(dict(wall=now,clock_ns=rospy.Time.now().to_nsec() if snapshot['initialized'] else None,
            stage=stage,navigation=nav,encoder=window.bridge.encoder_snapshot(),command=window.bridge.control.command()))
        elapsed=now-stage_at
        if stage==0:
            if not snapshot['initialized'] or not all(h['state']=='live' for h in snapshot['health'].values()):return
            check('requested_scene_matches',bool(rospy.get_param('/navigation_fixture',False)) is not args.main)
            pubs=[node for topic,nodes in rosgraph.Master('/navigation_safety').getSystemState()[0] if topic=='/cmd_vel' for node in nodes]
            check('single_publisher',pubs==[rospy.get_name()])
            sub=rospy.Subscriber('/cmd_vel',Twist,command,queue_size=200)
            window.navigation_card.enable.setChecked(True);window.navigation_card.debug.setChecked(True);window.object_card.enable.setChecked(True)
            if args.localization:window.localization_card.enable.setChecked(True)
            stage=1;stage_at=now
        elif stage==1 and nav['can_start']:
            start();stage=2;stage_at=now
        elif stage==2 and args.estop_only:
            if report.get('estop_trigger_wall'):
                check('nonnull_auto_command_triggered_estop',any(row[1]>0 for row in report['commands']))
                check('estop_immediate_zero',window.bridge.control.command()==(0,0))
                stage=9;stage_at=now
            elif elapsed>3:raise TimeoutError('No live automatic command for emergency test')
        elif stage==2 and elapsed>1.2:
            check('following_before_obstacle',nav['state']=='FOLLOWING' and window.bridge.control.command()[0]>0)
            obstacle();report['obstacle_inserted_wall']=time.monotonic();stage=3;stage_at=now
        elif stage==3 and nav['state']!='FOLLOWING':
            check('physical_lidar_stops',nav['state']=='PAUSED' and 'Препятствие' in nav['reason'])
            check('obstacle_command_zero',window.bridge.control.command()==(0,0))
            report['obstacle_stop_latency_s']=now-report['obstacle_inserted_wall']
            report['obstacle_stop_navigation']=nav
            stage=31;stage_at=now
        elif stage==31 and elapsed>.5 and snapshot['images']['line']['arrived']>report['obstacle_inserted_wall']:
            # Capture a GUI snapshot refreshed AFTER insertion, then remove.
            report['obstacle_image_arrived']=snapshot['images']['line']['arrived']
            captures.extend([('obstacle_panel.png',window.grab().toImage()),('obstacle_lidar.png',window.lidar.grab().toImage()),
                ('obstacle_camera.png',snapshot['images']['line']['image'].copy())])
            remove_obstacle();stage=4;stage_at=now
        elif stage==3 and elapsed>1.2:
            raise TimeoutError('Physical laser stop did not occur within bounded 1.2s')
        elif stage==4 and elapsed>3 and nav['can_start']:
            check('obstacle_removal_no_resume',not nav['following'] and window.bridge.control.command()==(0,0))
            start();stage=5;stage_at=now
        elif stage==5 and elapsed>1.:
            check('following_before_camera_loss',nav['state']=='FOLLOWING')
            detached=next(s for s in window.bridge._subscribers if s.resolved_name=='/camera_line/image');detached.unregister()
            report['camera_lost_wall']=now;stage=6;stage_at=now
        elif stage==6 and elapsed>1.:
            check('lost_line_latches_stop',nav['state'] in ('LOST_LANE','PAUSED') and not nav['following'])
            check('lost_line_command_zero',window.bridge.control.command()==(0,0))
            restore();stage=7;stage_at=now
        elif stage==7 and elapsed>3 and nav['can_start']:
            check('camera_recovery_no_resume',not nav['following'] and window.bridge.control.command()==(0,0))
            start();stage=8;stage_at=now
        elif stage==8 and elapsed>1.:
            check('following_before_estop',nav['state']=='FOLLOWING' and window.bridge.control.command()[0]>0)
            check('published_nonzero_before_estop',bool(report['commands']) and report['commands'][-1][1]>0 and now-report['commands'][-1][0]<.3)
            report['estop_trigger_wall']=time.monotonic()
            report['estop_entrypoint']='GUI emergency-stop button, during full sequence'
            window.estop_button.click();check('estop_immediate_zero',window.bridge.control.command()==(0,0))
            stage=9;stage_at=now
        elif stage==9 and elapsed>.6:
            check('estop_highest_priority',nav['state']=='EMERGENCY_STOP')
            window.release_estop_button.click();stage=10;stage_at=now
        elif stage==10 and elapsed>2.:
            check('estop_release_no_resume',not nav['following'] and window.bridge.control.command()==(0,0))
            window.mode_selector.setCurrentIndex(0)
            check('manual_mode_preserved',window.bridge.control.mode=='manual' and window.bridge.control.command()==(0,0))
            stop()
    except Exception:stop(traceback.format_exc())


timer=QTimer();timer.timeout.connect(tick);timer.start(100);app.exec_()
if sub is not None:sub.unregister()
for name,image in captures:image.save(str(OUT/name))
report['success']=not report.get('error') and all(report['checks'].values())
report['localization']=window.bridge.localization.diagnostic() if args.localization else None
if report.get('first_zero_after_estop'):
    report['estop_zero_latency_s']=report['first_zero_after_estop']-report['estop_trigger_wall']
(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report.get(k) for k in ('success','checks','error','obstacle_stop_latency_s','estop_zero_latency_s')},indent=2))
sys.exit(0 if report['success'] else 1)
