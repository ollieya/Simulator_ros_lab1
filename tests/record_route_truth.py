"""Independent Gazebo evaluator. Writes samples and publishes no ROS topics."""
import json
import argparse
import signal
import time

from gazebo_msgs.srv import GetModelState
import rospy
from tf.transformations import euler_from_quaternion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output')
    parser.add_argument('--abort-file')
    args = parser.parse_args()
    rospy.init_node('route_trial_truth', anonymous=True, disable_signals=True)
    rospy.wait_for_service('/gazebo/get_model_state', 20)
    lookup = rospy.ServiceProxy('/gazebo/get_model_state', GetModelState)
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    with open(args.output, 'w', encoding='utf-8', buffering=1) as out:
        while not stopped:
            state = lookup('autorace', 'world')
            if state.success:
                p, q = state.pose.position, state.pose.orientation
                yaw = euler_from_quaternion((q.x, q.y, q.z, q.w))[2]
                print(json.dumps(dict(wall=time.monotonic(), clock_ns=rospy.Time.now().to_nsec(),
                                      x=p.x, y=p.y, yaw=yaw, v=state.twist.linear.x,
                                      omega=state.twist.angular.z)), file=out)
                if args.abort_file and (not .79<=p.x<=1.094 or abs(p.y+1.75)>.018 or abs(yaw)>.055):
                    with open(args.abort_file,'w',encoding='utf-8') as flag:
                        flag.write('Independent evaluator detected an excursion from the trial envelope\n')
            time.sleep(.12)


if __name__ == '__main__':
    main()
