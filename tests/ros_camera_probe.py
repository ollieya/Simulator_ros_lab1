"""Independent fast read-only ROS observer; disk write only after acquisition."""
import json,sys,time,threading
import rospy
from sensor_msgs.msg import Image
rospy.init_node('camera_timing_observer',anonymous=True,disable_signals=True)
rows=[]
def receive(m,c): rows.append([time.monotonic(),c,m.header.stamp.to_nsec(),m.header.seq,rospy.Time.now().to_nsec()])
subs=[rospy.Subscriber(t,Image,receive,callback_args=c,queue_size=1,buff_size=2**23)
      for c,t in [('front','/camera/image'),('line','/camera_line/image')]]
threading.Event().wait(float(sys.argv[1]))
for s in subs: s.unregister()
print(json.dumps(rows))
