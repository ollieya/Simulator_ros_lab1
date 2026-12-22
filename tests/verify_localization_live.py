"""Stationary real camera/localization trials; independent evaluation, no Start.
All image/JSON exports occur after the worker closes. No synthetic positives.
"""
import argparse,copy,json,math,pathlib,sys,time,traceback,xml.etree.ElementTree as ET
import psutil
import rospy,rosgraph
from gazebo_msgs.srv import GetModelState,DeleteModel,SpawnModel
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist,Pose
from tf.transformations import euler_from_quaternion
from tf.transformations import quaternion_from_euler
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication
from robot_panel.window import PanelWindow
from robot_panel.landmark_localization import angle
ROOT=pathlib.Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--zone',choices=('main','main_light','parking','stop','tunnel','light'),default='main');p.add_argument('--seconds',type=float,default=15);p.add_argument('--safety',action='store_true');p.add_argument('--tunnel-distance',type=float,default=.75);p.add_argument('--output-root',type=pathlib.Path,default=ROOT/'evidence/localization');args=p.parse_args()
OUT=args.output_root/args.name;OUT.mkdir(parents=True,exist_ok=False)
setup={'parking':[-.01,1.95,0.],'stop':[-2.10,1.04,0.],'tunnel':[-1.544,-.75,math.pi/2],'light':[.55,-1.95,0.]}
setup['tunnel'][1]=-args.tunnel_distance
app=QApplication(sys.argv);app.setQuitOnLastWindowClosed(False);w=PanelWindow();w.show()
report=dict(checks={},samples=[],commands=[],events=[],setup='main mission' if args.zone=='main' else 'Separate physical fixture, stationary placement in '+args.zone,
    continuous_three_zone_traversal=False,positive_input='Real unchanged robot cameras + original SDF models',fixture_zone=args.zone)
w.bridge.event.connect(lambda text,level:report['events'].append([text,level]))
start=time.monotonic();enabled=None;closing=None;sub=None;captures=[];stage=0;stage_at=None;detached=None;normal_map=None;removed=False;ticks=[];resources=[];process=psutil.Process();last_resource=0
def check(name,ok):
 report['checks'][name]=bool(ok)
 if not ok:raise AssertionError(name)
def restore():
 global detached
 if detached:
  w.bridge._subscribers.remove(detached);w.bridge._subscribers.append(rospy.Subscriber('/camera/image',Image,w.bridge._receive,callback_args='front',queue_size=1,buff_size=2**23));detached=None
def capture(name):
 captures.extend([(name+'_card.png',w.localization_card.grab().toImage()),(name+'_panel.png',w.grab().toImage())])
 if w.last_snapshot:
  for camera,data in w.last_snapshot['images'].items():captures.append((name+'_'+camera+'.png',data['image'].copy()))
  from robot_panel.image_rendering import render_image
  cache=w.bridge.camera_pipeline.cache.get('front')
  if cache:
   captures.append((name+'_front_raw.png',render_image(cache[1],(),False)))
   report.setdefault('raw_capture_versions',{})[name]=cache[0]
 w.localization_dialog.show();w.localization_dialog.refresh();captures.append((name+'_map.png',w.localization_dialog.grab().toImage()));w.localization_dialog.hide()
def evaluate():
 s=rospy.ServiceProxy('/gazebo/get_model_state',GetModelState)('autorace','world');q=s.pose.orientation
 check('read_only_evaluator_ok',s.success)
 return [s.pose.position.x,s.pose.position.y,euler_from_quaternion([q.x,q.y,q.z,q.w])[2]]
def remove_landmark():
 global removed
 check('fixture_object_manipulation_only',rospy.get_param('/localization_fixture',False) is True)
 result=rospy.ServiceProxy('/gazebo/delete_model',DeleteModel)('traffic_'+args.zone);check('fixture_landmark_removed',result.success);removed=True
def replace_landmark():
 global removed
 if not removed:return
 lm=next(x for x in w.bridge.localization.map.data['landmarks'] if x['id']==args.zone+'_original');values=list(map(float,lm['source']['include_pose'].split()))
 pose=Pose();pose.position.x,pose.position.y,pose.position.z=values[:3];q=quaternion_from_euler(*values[3:]);pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w=q
 tree=ET.parse(str(ROOT/lm['source']['model']));outer=tree.getroot().find('model/pose')
 if outer is not None:outer.text='0 0 0 0 0 0'  # Spawn API composes; include/pose had overridden this root.
 result=rospy.ServiceProxy('/gazebo/spawn_sdf_model',SpawnModel)('traffic_'+args.zone,ET.tostring(tree.getroot(),encoding='unicode'),'',pose,'world');check('fixture_landmark_restored',result.success);removed=False
def finish(error=None):
 global closing
 if closing:return
 if error:report['error']=error
 restore();replace_landmark();w.bridge.emergency_stop();report['diagnostic']=w.bridge.localization.diagnostic();report['final_encoder']=w.bridge.encoder_snapshot()
 report['loop_s']=list(w.bridge.loop_timings);capture('final');closing=time.monotonic();w.close()
def tick():
 global enabled,sub,stage,stage_at,detached,normal_map,last_resource
 try:
  now=time.monotonic()
  ticks.append(now)
  if now-last_resource>.5:
   resources.append(dict(wall=now,cpu_percent_one_core=process.cpu_percent(),rss_bytes=process.memory_info().rss));last_resource=now
  if closing:
   if not w.bridge.isRunning():app.quit()
   return
  if now-start>80:raise TimeoutError('Stationary trial deadline')
  s=w.last_snapshot
  if not s or not s['initialized']:return
  if enabled is None:
   if not all(h['state']=='live' and h['count']>=4 for h in s['health'].values()) or w.bridge.encoder_snapshot()['state']!='active':return
   pubs=[n for t,ns in rosgraph.Master('/localization_test').getSystemState()[0] if t=='/cmd_vel' for n in ns];check('sole_existing_publisher',pubs==[rospy.get_name()])
   sub=rospy.Subscriber('/cmd_vel',Twist,lambda m:report['commands'].append([time.monotonic(),m.linear.x,m.angular.z]),queue_size=200)
   report['truth_before']=evaluate()
   seed=[.8,-1.747,0.] if args.zone=='main' else ([.90,-1.68,0.] if args.zone=='main_light' else [setup[args.zone][0]+.10,setup[args.zone][1]-.07,setup[args.zone][2]])
   report['initial_estimate']=seed
   for box,value in zip(w.localization_card.initial,[seed[0],seed[1],math.degrees(seed[2])]):box.setValue(value)
   w.localization_card.enable.setChecked(True);w.lane_card.enable.setChecked(True)
   w.image_controls.camera_modes['front'].setCurrentIndex(3);w.image_controls.camera_modes['line'].setCurrentIndex(3)
   enabled=now;stage_at=now;return
  r=w.bridge.localization_snapshot();report['samples'].append(dict(wall=now,clock_ns=rospy.Time.now().to_nsec(),localization=r,objects=copy.deepcopy(s['objects']),encoder=w.bridge.encoder_snapshot()))
  check('all_actual_commands_zero',all(v==0 and a==0 for _,v,a in report['commands']))
  if stage==0 and now-stage_at>=args.seconds:
   capture('corrected');report['before_faults']=w.bridge.localization.diagnostic();report['truth_after']=evaluate()
   check('raw_odometry_unmodified',abs(w.bridge.encoder_snapshot()['x'])<.0005 and abs(w.bridge.encoder_snapshot()['y'])<.0005)
   if args.zone!='main':
    expected='main_light_original' if args.zone=='light' else args.zone+'_original'
    check('expected_static_landmark_matched',expected in r.get('landmark_ids',[]) or any(expected in c['landmark_ids'] for c in w.bridge.localization.corrections))
    check('real_corrections_observed',r['success_count']>=2)
    raw=r['raw_map_pose'];corrected=r['corrected_pose'];truth=report['truth_after']
    before=math.hypot(raw[0]-truth[0],raw[1]-truth[1]);after=math.hypot(corrected[0]-truth[0],corrected[1]-truth[1])
    report['metrics']=dict(position_error_before_m=before,position_error_after_m=after,heading_error_before_deg=abs(math.degrees(angle(raw[2]-truth[2]))),
       heading_error_after_deg=abs(math.degrees(angle(corrected[2]-truth[2]))),raw_map_pose=raw,corrected_pose=corrected,truth_pose=truth)
    check('position_error_reduced',after<before);check('single_landmark_does_not_claim_heading',not any(c['heading_observed'] for c in w.bridge.localization.corrections))
   else:
    check('main_has_real_object_observations',any(x['objects']['objects'] for x in report['samples']))
    check('main_no_false_correction_outside_static_zones',r['success_count']==0)
   if not args.safety:finish();return
   detached=next(x for x in w.bridge._subscribers if x.resolved_name=='/camera/image');detached.unregister();stage=1;stage_at=now
   report['success_before_loss']=r['success_count'];report['sigma_before_loss']=r['position_sigma_m']
  elif stage==1 and now-stage_at>1.:
   check('camera_loss_is_stale',r['state']=='STALE' or args.zone=='main' and r['state']=='WAITING_FOR_LANDMARK')
   check('old_frame_never_reused',r['success_count']==report['success_before_loss']);check('uncertainty_does_not_shrink_on_loss',r['position_sigma_m']>=report['sigma_before_loss'])
   restore();stage=2;stage_at=now
  elif stage==2 and now-stage_at>3:
   check('camera_recovers',s['health']['front']['state']=='live')
   if args.zone!='main':check('corrections_recover',r['success_count']>report['success_before_loss'])
   if args.zone in ('parking','stop','tunnel'):
    remove_landmark();stage=21;stage_at=now;return
   stage=22;stage_at=now
  elif stage==21 and now-stage_at>2:
   check('object_loss_without_camera_loss',s['health']['front']['state']=='live' and r['state']=='WAITING_FOR_LANDMARK')
   report['count_without_object']=r['success_count'];replace_landmark();stage=22;stage_at=now
  elif stage==22 and now-stage_at>3:
   if args.zone in ('parking','stop','tunnel'):check('physical_object_recovery',r['success_count']>report['count_without_object'])
   normal_map=w.bridge.localization.map
   bad=copy.deepcopy(normal_map.data)
   for lm in bad['landmarks']:
    lm['position_xy_m'][0]+=2
    for face in lm['faces']:face['point_xyz_m'][0]+=2
   from robot_panel.landmark_localization import LandmarkMap
   with w.bridge.localization.lock:w.bridge.localization.map=LandmarkMap(bad)
   report['success_before_wrong_map']=r['success_count'];stage=3;stage_at=now
  elif stage==3 and now-stage_at>2:
   check('wrong_map_rejected',r['success_count']==report['success_before_wrong_map'])
   check('wrong_map_reason_explicit',r['state']=='REJECTED')
   with w.bridge.localization.lock:w.bridge.localization.map=normal_map
   w.estop_button.click();stage=4;stage_at=now
  elif stage==4 and now-stage_at>.6:
   check('emergency_priority_preserved',w.bridge.control.estop and w.bridge.control.command()==(0,0));w.release_estop_button.click();stage=5;stage_at=now
  elif stage==5 and now-stage_at>1.:
   check('release_does_not_start_motion',w.bridge.control.command()==(0,0));finish()
 except Exception:finish(traceback.format_exc())
timer=QTimer();timer.timeout.connect(tick);timer.start(100);app.exec_()
if sub:sub.unregister()
cache=w.bridge.camera_pipeline.cache.get('front');objects=w.bridge.camera_pipeline.objects
if cache and objects.get('source_version')==cache[0]:
 from robot_panel.image_rendering import render_image
 from robot_panel.object_rendering import draw_objects
 captures.append(('recognized_rgb.png',draw_objects(render_image(cache[1],(),False),objects,True,True,False)))
 report['recognized_rgb_metadata']=dict(source_version=cache[0],stamp_ns=objects['stamp_ns'],objects=objects['objects'])
for name,img in captures:img.save(str(OUT/name))
report['gui_max_gap_s']=max((b-a for a,b in zip(ticks,ticks[1:])),default=0);report['resources']=resources
report['checks']['gui_heartbeat_within_limit']=report['gui_max_gap_s']<.75
report['success']=not report.get('error') and all(report['checks'].values());(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(success=report['success'],checks=report['checks'],metrics=report.get('metrics'),error=report.get('error')),indent=2));sys.exit(0 if report['success'] else 1)
