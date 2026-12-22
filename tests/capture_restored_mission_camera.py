"""Final read-only image check. No panel, command publisher or world mutation."""
import json,pathlib,threading,time
import cv2,rospy,rosgraph
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from robot_panel.object_detection import ObjectDetector
ROOT=pathlib.Path(__file__).resolve().parents[1];OUT=ROOT/'evidence/autorace_mission/final_verification'
rospy.init_node('mission_final_camera_observer',anonymous=True)
frames=[];event=threading.Event();bridge=CvBridge()
def receive(m):
    if len(frames)>=5:return
    frames.append((m.header.stamp.to_nsec(),time.monotonic(),bridge.imgmsg_to_cv2(m,'rgb8').copy()))
    if len(frames)>=5:event.set()
sub=rospy.Subscriber('/camera/image',Image,receive,queue_size=1,buff_size=2**23)
if not event.wait(15):raise RuntimeError('Restored camera timeout')
sub.unregister();detector=ObjectDetector();results=[]
for i,(stamp,arrived,rgb) in enumerate(frames):results.append(detector.detect(rgb,stamp,arrived,i).result)
pubs=[node for topic,nodes in rosgraph.Master(rospy.get_name()).getSystemState()[0] if topic=='/cmd_vel' for node in nodes]
cv2.imwrite(str(OUT/'front_raw.png'),cv2.cvtColor(frames[-1][2],cv2.COLOR_RGB2BGR))
result=dict(read_only=True,cmd_vel_publishers=pubs,distinct_stamps=len({f[0] for f in frames}),observations=results,
    green_visible=any(o['type']=='TRAFFIC_LIGHT' and o['state']=='green' and o['validity']=='detected' for o in results[-1]['objects']))
(OUT/'camera_observation.json').write_text(json.dumps(result,indent=2)+'\n')
assert not pubs
print(json.dumps({k:result[k] for k in ('read_only','cmd_vel_publishers','distinct_stamps','green_visible')},indent=2))
rospy.signal_shutdown('Read-only final observation complete')
