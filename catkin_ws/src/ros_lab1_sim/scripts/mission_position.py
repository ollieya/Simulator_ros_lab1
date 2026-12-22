#!/usr/bin/env python3
"""Copy Gazebo world pose for official mission triggers; no odometry integration."""
import rospy
from gazebo_msgs.msg import ModelStates
from nav_msgs.msg import Odometry

rospy.init_node("mission_world_position")
publisher = rospy.Publisher("/simulation/ground_truth", Odometry, queue_size=1)
last = 0.0


def receive(states):
    global last
    if "autorace" not in states.name:
        return
    now = rospy.Time.now()
    if now.to_sec() >= last and now.to_sec() - last < 1.0 / 30:
        return
    last = now.to_sec()
    index = states.name.index("autorace")
    message = Odometry()
    message.header.stamp = now
    message.header.frame_id = "world"
    message.child_frame_id = "base_footprint"
    message.pose.pose = states.pose[index]
    message.twist.twist = states.twist[index]
    publisher.publish(message)


rospy.Subscriber("/gazebo/model_states", ModelStates, receive, queue_size=1)
rospy.spin()
