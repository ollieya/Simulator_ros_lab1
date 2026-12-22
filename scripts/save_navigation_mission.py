#!/usr/bin/env python3
"""Read-only TEST checkpoint used only to restore the ordinary launch after tests.

Never called by the working controller. Never calls set_model_state.
"""
import datetime
import argparse
import json
import pathlib
import rosgraph
import rospy
from gazebo_msgs.srv import GetModelState
from tf.transformations import euler_from_quaternion

root=pathlib.Path(__file__).resolve().parents[1]
rospy.init_node('navigation_mission_checkpoint',anonymous=True)
pubs=rosgraph.Master(rospy.get_name()).getSystemState()[0]
assert not [nodes for topic,nodes in pubs if topic=='/cmd_vel'], 'Close the panel before checkpoint'
state=rospy.ServiceProxy('/gazebo/get_model_state',GetModelState)('autorace','world')
assert state.success
assert max(abs(state.twist.linear.x),abs(state.twist.linear.y),abs(state.twist.angular.z))<1e-4
p,q=state.pose.position,state.pose.orientation
yaw=euler_from_quaternion([q.x,q.y,q.z,q.w])[2]
parser=argparse.ArgumentParser();parser.add_argument('--output',type=pathlib.Path,default=root/'evidence/navigation')
out=parser.parse_args().output;out.mkdir(parents=True,exist_ok=True)
data=dict(pose=[p.x,p.y,p.z,yaw],saved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    scope='Test checkpoint only; ordinary launch restoration after sequential isolated tests')
(out/'main_checkpoint.json').write_text(json.dumps(data,indent=2)+'\n')
script='#!/usr/bin/env bash\nset -eo pipefail\ncd "$(dirname "$0")/../.."\n'
script+='exec bash scripts/run.sh x_pos:={:.12f} y_pos:={:.12f} yaw_pos:={:.12f}\n'.format(p.x,p.y,yaw)
(out/'restore_main.sh').write_text(script)
print(json.dumps(data,indent=2))
