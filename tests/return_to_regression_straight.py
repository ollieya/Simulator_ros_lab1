"""Single bounded manual reverse through the existing UI/pump, own encoder limit.
No Gazebo state input or relocation. Rear laser corridor required throughout.
"""
import json,pathlib,sys,time,traceback,math
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication
import rosgraph,rospy
from geometry_msgs.msg import Twist
from robot_panel.window import PanelWindow
from robot_panel.control import ControlConfig
OUT=pathlib.Path(__file__).resolve().parents[1]/'evidence/navigation_stability/manual_return'
OUT.mkdir(exist_ok=False)
app=QApplication(sys.argv);app.setQuitOnLastWindowClosed(False)
w=PanelWindow(control_config=ControlConfig(linear_speed_m_s=.01,angular_speed_rad_s=.02));w.show()
report={'commands':[],'samples':[],'preparation_right_angle_rad':.0711,
        'angle_basis':'Undo the recorded lidar regression left turn; fixed manual angle, own encoder feedback'}
started=time.monotonic();baseline=None;closing=None;sub=None;images=[];turn_start=None;turn_stop=None
def finish(error=None):
 global closing
 if closing:return
 if error:report['error']=error
 w.motion_buttons['stop'].click();w.bridge.emergency_stop();report['final_encoder']=w.bridge.encoder_snapshot()
 images.append(w.grab().toImage());closing=time.monotonic();w.close()
def tick():
 global baseline,closing,sub,turn_start,turn_stop
 try:
  if closing:
   if not w.bridge.isRunning():app.quit()
   return
  if time.monotonic()-started>40:raise TimeoutError('Bounded return expired')
  s=w.last_snapshot;e=w.bridge.encoder_snapshot()
  if baseline is not None and e['state']!='active':raise RuntimeError('Own encoder invalid during return')
  if not s or e['state']!='active' or not w.bridge.control.ready:return
  points=s['lidar'].get('safety_points',[])
  assert s['lidar']['state']=='live' and len(points)>100
  assert not any(-.35<x<.05 and abs(y)<.17 for x,y in points),'Rear corridor blocked'
  if turn_start is None:
   if not w.motion_buttons['backward'].isEnabled():return
   pubs=[n for t,ns in rosgraph.Master('/regression_return').getSystemState()[0] if t=='/cmd_vel' for n in ns]
   assert pubs==[rospy.get_name()]
   sub=rospy.Subscriber('/cmd_vel',Twist,lambda m:report['commands'].append([time.monotonic(),m.linear.x,m.angular.z]),queue_size=200)
   assert s['lidar']['minimum_m']>.25
   turn_start=e;w.turn_buttons['right'].click();return
  if turn_stop is None:
   if math.radians(e['heading_deg']-turn_start['heading_deg'])<=-.0711:
    w.turn_buttons['straight'].click();turn_stop=time.monotonic()
   return
  if baseline is None:
   if time.monotonic()-turn_stop<.6:return
   baseline=e;report['baseline']=e;w.motion_buttons['backward'].click();return
  report['samples'].append({'wall':time.monotonic(),'encoder':e,'command':w.bridge.control.command()})
  if e['path_m']-baseline['path_m']>=.10:
   report['distance_m']=e['path_m']-baseline['path_m'];finish()
 except Exception:finish(traceback.format_exc())
timer=QTimer();timer.timeout.connect(tick);timer.start(50);app.exec_()
if sub:sub.unregister()
for i,img in enumerate(images):img.save(str(OUT/('panel%d.png'%i)))
report['success']=not report.get('error') and report.get('distance_m',0)>=.1
(OUT/'report.json').write_text(json.dumps(report,indent=2));print(report['success'],report.get('error'));sys.exit(0 if report['success'] else 1)
