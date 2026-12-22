"""One real Qt mission trial. Truth is read by a separate evaluation thread only.

No world mutations, lamp control, teleportation, extra velocity publisher or
automatic retry. A protected partial traversal is reported as partial.
"""
import argparse,copy,json,math,pathlib,sys,threading,time,traceback
import rospy,rosgraph
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image
from gazebo_msgs.srv import GetModelState
from tf.transformations import euler_from_quaternion
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication
from robot_panel.window import PanelWindow

ROOT=pathlib.Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--drive',action='store_true');p.add_argument('--safety',action='store_true');p.add_argument('--seconds',type=float,default=90)
p.add_argument('--output-root',type=pathlib.Path,default=ROOT/'evidence/autorace_mission');args=p.parse_args()
if args.safety and not args.drive:raise ValueError('Safety requires explicit --drive')
OUT=args.output_root/args.name;OUT.mkdir(parents=True,exist_ok=False)
app=QApplication(sys.argv);app.setQuitOnLastWindowClosed(False);w=PanelWindow();w.show()
report=dict(mode='bounded prefix' if args.drive else 'stationary preview',checks={},samples=[],commands=[],events=[],truth=[],operator_interventions=[],attempted_starts=0,
    full_route_attempted=False,finish=False,policy='No prerequisite bypass or automatic retry; truth evaluation only')
w.bridge.event.connect(lambda text,level:report['events'].append([text,level]))
started=time.monotonic();prepared=None;armed=None;closing=None;stopping=None;sub=None;captures=[];ticks=[];worker=None;halt=threading.Event();raw_versions=set();safety_phase=0;safety_at=None;detached=None

def evaluate():
    proxy=rospy.ServiceProxy('/gazebo/get_model_state',GetModelState)
    while not halt.is_set():
        try:
            s=proxy('autorace','world');q=s.pose.orientation
            if s.success:report['truth'].append(dict(wall=time.monotonic(),clock_ns=rospy.Time.now().to_nsec(),pose=[s.pose.position.x,s.pose.position.y,euler_from_quaternion([q.x,q.y,q.z,q.w])[2]],
                v=math.hypot(s.twist.linear.x,s.twist.linear.y),omega=s.twist.angular.z))
        except Exception as e:report.setdefault('observer_errors',[]).append(str(e))
        halt.wait(.2)

def command(m):report['commands'].append(dict(wall=time.monotonic(),clock_ns=rospy.Time.now().to_nsec(),v=m.linear.x,omega=m.angular.z))
def check(name,ok):
    report['checks'][name]=bool(ok)
    if not ok:raise AssertionError(name)
def capture():
    captures.extend([('panel.png',w.grab().toImage()),('mission_card.png',w.mission_card.grab().toImage())])
    w.mission_dialog.show();w.mission_dialog.refresh();captures.append(('mission_map.png',w.mission_dialog.grab().toImage()));w.mission_dialog.hide()
    if w.last_snapshot:
        for camera,data in w.last_snapshot['images'].items():captures.append((camera+'_diagnostic.png',data['image'].copy()))
    from robot_panel.image_rendering import render_image
    for camera in ('front','line'):
        cache=w.bridge.camera_pipeline.cache.get(camera)
        if cache:captures.append((camera+'_raw.png',render_image(cache[1],(),False)))

def stop(reason,error=None):
    global stopping
    if stopping is not None:return
    report['reason']=reason
    if error:report['error']=error
    report['mission_at_stop']=w.bridge.mission_snapshot(True);capture()
    w.bridge.pause_mission();report['operator_interventions'].append({'action':'test-end pause after observed limit/failure','wall':time.monotonic()})
    stopping=time.monotonic()

def tick():
    global prepared,armed,sub,closing,stopping,worker,safety_phase,safety_at,detached
    now=time.monotonic();ticks.append(now)
    try:
        if closing is not None:
            if not w.bridge.isRunning():timer.stop();app.quit()
            return
        if stopping is not None:
            if now-stopping<3:return
            report['final_encoder']=w.bridge.encoder_snapshot();report['final_command']=w.bridge.control.command()
            report['checks']['actual_stop']=report['final_encoder']['stationary'] and report['final_command']==(0.,0.)
            closing=now;w.close();return
        snap=w.last_snapshot
        if not snap or not snap['master'] or (prepared is None and not w.bridge.control.ready):
            if now-started>60:stop('Не готов ROS', 'startup timeout')
            return
        if sub is None:
            sub=rospy.Subscriber('/cmd_vel',Twist,command,queue_size=200)
            worker=threading.Thread(target=evaluate,daemon=True);worker.start()
        if prepared is None:
            if not w.bridge.encoder_snapshot()['stationary']:return
            w._prepare_mission();check('prepared',w.bridge.mission_snapshot()['enabled']);prepared=now
            check('manual_blocked',not w.bridge.control.enabled)
            check('legacy_lane_start_blocked',not w.bridge.start_following())
            return
        d=w.bridge.mission_snapshot(True);m=d['result'];nav=w.bridge.navigation_snapshot();enc=w.bridge.encoder_snapshot()
        report['samples'].append(dict(wall=now,clock_ns=rospy.Time.now().to_nsec(),mission=m,navigation=nav,encoder=enc,localization=w.bridge.localization_snapshot(),
            lane=copy.deepcopy(snap.get('lane')),objects=copy.deepcopy(snap.get('objects')),health=copy.deepcopy(snap['health']),command=w.bridge.control.command(),
            lidar=dict(state=snap['lidar']['state'],minimum_m=snap['lidar'].get('minimum_m'),safety_points=len(snap['lidar'].get('safety_points',[])))))
        cache=w.bridge.camera_pipeline.cache.get('front')
        if cache and cache[0] not in raw_versions and len(raw_versions)<12:
            from robot_panel.image_rendering import render_image
            name='front_sequence_{:02d}.png'.format(len(raw_versions));raw_versions.add(cache[0])
            captures.append((name,render_image(cache[1],(),False)))
            report.setdefault('saved_frames',[]).append(dict(file=name,version=cache[0],objects=copy.deepcopy(snap.get('objects'))))
        if armed is None:
            check('pre_start_zero',w.bridge.control.command()==(0,0))
            if now-prepared<4:return
            if not all(snap['health'][c]['state']=='live' for c in ('front','line')) or not m.get('pose') or not nav.get('can_start'):
                if now-prepared>30:stop('Датчики не готовы', 'preparation timeout')
                return
            check('both_cameras_live',True);check('lane_ready',True);check('localized_pose_present',True)
            pubs=[n for topic,nodes in rosgraph.Master('/mission_verification').getSystemState()[0] if topic=='/cmd_vel' for n in nodes]
            report['publishers']=pubs;check('single_publisher',pubs==[rospy.get_name()])
            if not args.drive:stop('Недвижимая подготовка завершена');return
            if not nav.get('can_start'):
                if now-prepared>18:stop('Не готова разметка: '+nav['reason'])
                return
            if not m.get('pose'):return
            w._sync_control();check('start_button_enabled',w.mission_card.start.isEnabled())
            w.mission_card.start.click();report['attempted_starts']+=1;armed=now
            check('explicit_start_accepted',w.bridge.mission_snapshot()['state']=='WAITING_FOR_START')
            print('mission armed',flush=True);return
        if args.safety:
            if safety_phase==0 and m['path_m']>.02 and w.bridge.control.command()[0]>0:
                check('positive_before_front_loss',True)
                detached=next(s for s in w.bridge._subscribers if s.resolved_name=='/camera/image');detached.unregister()
                safety_phase=1;safety_at=now;report['front_detached_wall']=now;return
            if safety_phase==1 and now-safety_at>1.8:
                check('front_loss_latched_zero',m['state']=='PAUSED' and w.bridge.control.command()==(0,0))
                check('front_loss_actual_rest',enc['stationary'])
                w.bridge._subscribers.remove(detached);w.bridge._subscribers.append(rospy.Subscriber('/camera/image',Image,w.bridge._receive,callback_args='front',queue_size=1,buff_size=2**23));detached=None
                safety_phase=2;safety_at=now;return
            if safety_phase==2 and now-safety_at>3:
                check('front_recovery_no_resume',m['state']=='PAUSED' and w.bridge.control.command()==(0,0))
                check('front_recovered',snap['health']['front']['state']=='live')
                w._sync_control();check('restart_enabled',w.mission_card.start.isEnabled());w.mission_card.start.click()
                report['attempted_starts']+=1;report['operator_interventions'].append({'action':'explicit restart after camera recovery','wall':now})
                check('explicit_restart_waits_green',w.bridge.mission_snapshot()['state']=='WAITING_FOR_START')
                safety_phase=3;safety_at=now;return
            if safety_phase==3 and m['path_m']>.04 and w.bridge.control.command()[0]>0:
                check('positive_before_gui_estop',True);w.estop_button.click()
                check('gui_estop_immediate_zero',w.bridge.control.command()==(0,0))
                report['operator_interventions'].append({'action':'GUI emergency stop during positive command','wall':now})
                safety_phase=4;safety_at=now;return
            if safety_phase==4 and now-safety_at>1.8:
                check('gui_estop_actual_rest',enc['stationary']);check('gui_estop_mission_latched',m['state']=='EMERGENCY_STOP')
                w._sync_control();w.release_estop_button.click();safety_phase=5;safety_at=now;return
            if safety_phase==5 and now-safety_at>2:
                check('estop_release_no_resume',not w.bridge.control.estop and m['state']=='EMERGENCY_STOP' and w.bridge.control.command()==(0,0))
                check('estop_requires_prepare',not w.bridge.start_mission());stop('Защиты миссии проверены');return
            if safety_phase in (1,2,4,5):return
        if m['state'] in ('PAUSED','FAULT','LOST_LOCALIZATION','EMERGENCY_STOP'):
            stop(m['reason']);return
        if now-armed>args.seconds:stop('Ограничение времени испытания');return
    except Exception:stop('Ошибка испытания',traceback.format_exc())

timer=QTimer();timer.timeout.connect(tick);timer.start(100);app.exec_()
halt.set()
if worker:worker.join(2)
if sub:sub.unregister()
for name,img in captures:img.save(str(OUT/name))
report['localization']=w.bridge.localization.diagnostic()
report['gui_max_gap_s']=max((b-a for a,b in zip(ticks,ticks[1:])),default=0)
report['max_own_path_m']=max((s['mission']['path_m'] for s in report['samples']),default=0)
report['continuous_prefix_completed']='initial_straight' in report.get('mission_at_stop',{}).get('result',{}).get('completed',[])
report['nonzero_commands']=sum(abs(c['v'])+abs(c['omega'])>1e-9 for c in report['commands'])
report['checks']['preview_no_motion']=args.drive or report['nonzero_commands']==0
report['success']=not report.get('error') and all(report['checks'].values())
(OUT/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
print(json.dumps({k:report.get(k) for k in ('success','checks','reason','error','max_own_path_m','continuous_prefix_completed','nonzero_commands')},indent=2,ensure_ascii=False))
sys.exit(0 if report['success'] else 1)
