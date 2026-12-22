"""Stationary real application profiler. No Start; bounded in-memory instrumentation.

Native/ROS probes are observers, not publisher internals: receipt times are upper
bounds on transport delay, not exact publication-entry timestamps.
"""
import collections, functools, json, os, pathlib, subprocess, sys, time, threading
import numpy as np
import psutil
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication
import rospy
from geometry_msgs.msg import Twist
import cv_bridge
from robot_panel import camera_pipeline as cp, perspective_correction as pc, window as win
from robot_panel.lane_controller import LaneController
from robot_panel.ros_bridge import RosBridge
from robot_panel.landmark_localization import LandmarkLocalizer

root=pathlib.Path(__file__).resolve().parents[1]
out=pathlib.Path(os.environ.get('ROS_LAB_PROFILE_ROOT',str(root/'evidence/navigation_stability')))/sys.argv[1]; out.mkdir(parents=True,exist_ok=False)
duration=float(sys.argv[2]) if len(sys.argv)>2 else 30
timings=collections.defaultdict(list); arrivals=[]; decisions=[]; commands=[]; resources=[]
def wrap(owner,name,label):
    original=getattr(owner,name)
    @functools.wraps(original)
    def measured(*a,**k):
        begin=time.monotonic()
        try: return original(*a,**k)
        finally: timings[label].append([begin,(time.monotonic()-begin)*1000])
    setattr(owner,name,measured)
wrap(cv_bridge.CvBridge,'imgmsg_to_cv2','cv_bridge')
wrap(pc.CameraCalibration,'warp','perspective')
wrap(cp.LaneDetector,'detect','lanes')
wrap(cp.ObjectDetector,'detect','objects')
for name in ('render_image','draw_lane_overlay','mark_unavailable','process_rgb','draw_navigation','draw_objects','debug_image'):
    wrap(cp,name,name)
wrap(cp.CameraPipeline,'process','pipeline')
wrap(win.CameraView,'_scale_image','gui_scale')
wrap(win.CameraView,'paintEvent','gui_camera_paint')
wrap(win.PanelWindow,'refresh','gui_refresh')
wrap(LandmarkLocalizer,'update','localization')
wrap(LandmarkLocalizer,'add_odometry','localization_history')
for name in ('_camera_tf_error','_check_navigation_publishers','_lidar_snapshot'):
    wrap(RosBridge,name,name)
original_receive=RosBridge._receive
def receive(self,m,key):
    if key in ('line','front'): arrivals.append([time.monotonic(),key,m.header.stamp.to_nsec(),m.header.seq])
    return original_receive(self,m,key)
RosBridge._receive=receive
original_update=LaneController.update
def update(self,lane,encoder,scan,now,clock_ns,**kw):
    result=original_update(self,lane,encoder,scan,now,clock_ns,**kw)
    decisions.append(dict(wall=now,age=now-lane['arrived'] if lane.get('arrived') else None,
        ros_age=(clock_ns-lane['stamp_ns'])*1e-9 if clock_ns and lane.get('stamp_ns') else None,
        state=result['state'],can_start=result['can_start'],reason=result['reason'],quality=lane.get('quality'),
        version=lane.get('source_version')))
    return result
LaneController.update=update
stop=threading.Event()
def monitor():
    tracked={}
    while not stop.is_set():
        row=dict(wall=time.monotonic(),processes=[],ram=psutil.virtual_memory()._asdict())
        for p in psutil.process_iter(['pid','name','cmdline']):
            try:
                if p.pid==os.getpid() or p.info['name'] in ('gzserver','gzclient') or any('camera_probe' in s for s in (p.info['cmdline'] or [])):
                    item=tracked.setdefault(p.pid,p)
                    row['processes'].append(dict(pid=p.pid,name=p.info['name'],cpu=item.cpu_percent(),rss=item.memory_info().rss))
            except psutil.Error: pass
        resources.append(row); stop.wait(.5)
thread=threading.Thread(target=monitor,daemon=True);thread.start()
nativefile=(out/'native.csv').open('w'); rosfile=(out/'ros.json').open('w')
native=subprocess.Popen(['/tmp/gazebo_camera_probe',str(int(duration+8))],stdout=nativefile)
ros=subprocess.Popen(['/usr/bin/python3','tests/ros_camera_probe.py',str(duration+8)],stdout=rosfile)
app=QApplication(sys.argv);app.setQuitOnLastWindowClosed(False)
window=win.PanelWindow();window.show(); start=time.monotonic(); enabled=False; closing=False; sub=None; captures=[]
def tick():
    global enabled,closing,sub
    if closing:
        if not window.bridge.isRunning(): app.quit()
        return
    if not enabled and window.last_snapshot and window.last_snapshot.get('initialized'):
        window.navigation_card.enable.setChecked(True);window.navigation_card.debug.setChecked(True)
        window.object_card.enable.setChecked(True)
        if os.environ.get('ROS_LAB_PROFILE_LOCALIZATION')=='1':window.localization_card.enable.setChecked(True)
        sub=rospy.Subscriber('/cmd_vel',Twist,lambda m:commands.append([time.monotonic(),m.linear.x,m.angular.z]),queue_size=200)
        enabled=True
    if time.monotonic()-start>=duration:
        captures.append(window.grab().toImage());window.bridge.emergency_stop();window.close();closing=True
timer=QTimer();timer.timeout.connect(tick);timer.start(50)
app.exec_();stop.set();thread.join(2);native.wait();ros.wait();nativefile.close();rosfile.close()
for key,entry in window.bridge.camera_pipeline.cache.items():
    np.save(str(out/(key+'_raw.npy')),entry[1])
for i,img in enumerate(captures): img.save(str(out/('panel%d.png'%i)))
data=dict(timings=timings,arrivals=arrivals,decisions=decisions,commands=commands,resources=resources,
    loop_s=list(window.bridge.loop_timings),start=start,duration=duration,
    policy='Stationary; never Start; probes store metadata only; report and PNG after worker closes')
(out/'raw.json').write_text(json.dumps(data))
def stats(values):
    return dict(n=len(values),p50=float(np.percentile(values,50)),p95=float(np.percentile(values,95)),maximum=max(values)) if values else {}
summary={k:stats([x[1] for x in v if x[0]>start+5]) for k,v in timings.items()}
summary['lane_age_wall_s']=stats([d['age'] for d in decisions if d['age'] is not None and d['wall']>start+5])
summary['lane_age_ros_s']=stats([d['ros_age'] for d in decisions if d['ros_age'] is not None and d['wall']>start+5])
summary['command_period_s']=stats([b[0]-a[0] for a,b in zip(commands,commands[1:])])
summary['all_zero']=all(x[1]==0 and x[2]==0 for x in commands)
summary['ready_fraction']=sum(d['can_start'] for d in decisions if d['wall']>start+5)/max(1,sum(d['wall']>start+5 for d in decisions))
(out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
