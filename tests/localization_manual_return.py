"""One .12m manual reverse on the main starting straight, sole existing pump.
Distance uses own encoders, rear clearance uses lidar; never sets model pose.
"""
import json,pathlib,time,sys,traceback
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import QTimer
import rospy,rosgraph
from geometry_msgs.msg import Twist
from robot_panel.window import PanelWindow
from robot_panel.control import ControlConfig
OUT=pathlib.Path(__file__).resolve().parents[1]/'evidence/localization/manual_return';OUT.mkdir(exist_ok=False)
app=QApplication(sys.argv);app.setQuitOnLastWindowClosed(False);w=PanelWindow(control_config=ControlConfig(linear_speed_m_s=.01,angular_speed_rad_s=.02));w.show()
report={'commands':[],'samples':[]};started=time.monotonic();baseline=None;closing=None;sub=None
def stop(error=None):
 global closing
 if closing:return
 if error:report['error']=error
 w.bridge.emergency_stop();report['final_encoder']=w.bridge.encoder_snapshot();closing=time.monotonic();w.close()
def tick():
 global baseline,closing,sub
 try:
  if closing:
   if not w.bridge.isRunning():app.quit()
   return
  if time.monotonic()-started>40:raise TimeoutError('Reverse bounded timeout')
  s=w.last_snapshot;e=w.bridge.encoder_snapshot()
  if not s:return
  if baseline is not None and (e['state']!='active' or not w.bridge.control.ready):raise RuntimeError('Lost readiness during return')
  if e['state']!='active' or not w.bridge.control.ready:return
  points=s['lidar'].get('safety_points',[])
  assert s['lidar']['state']=='live' and len(points)>100 and not any(-.35<x<.05 and abs(y)<.17 for x,y in points),'Rear corridor unavailable'
  if baseline is None:
   w._sync_control()
   if not w.motion_buttons['backward'].isEnabled():return
   pubs=[n for t,ns in rosgraph.Master('/localization_reverse').getSystemState()[0] if t=='/cmd_vel' for n in ns];assert pubs==[rospy.get_name()]
   sub=rospy.Subscriber('/cmd_vel',Twist,lambda m:report['commands'].append([time.monotonic(),m.linear.x,m.angular.z]),queue_size=200)
   baseline=e;report['baseline']=e;w.motion_buttons['backward'].click();return
  path=e['path_m']-baseline['path_m'];report['samples'].append(dict(wall=time.monotonic(),encoder=e,path_m=path))
  if path>=.12:report['distance_m']=path;stop()
 except Exception:stop(traceback.format_exc())
timer=QTimer();timer.timeout.connect(tick);timer.start(50);app.exec_()
if sub:sub.unregister()
report['success']=not report.get('error') and report.get('distance_m',0)>=.12
(OUT/'report.json').write_text(json.dumps(report,indent=2));print(report['success'],report.get('error'));sys.exit(0 if report['success'] else 1)
