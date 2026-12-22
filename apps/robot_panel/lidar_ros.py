"""ROS TF adapter: resolve scanner into robot coordinates at scan acquisition time."""
import rospy
import tf2_ros

from .lidar_processing import RigidTransform


class LidarTf:
    def __init__(self):
        self.buffer = tf2_ros.Buffer(cache_time=rospy.Duration(10), debug=False)
        self.listener = tf2_ros.TransformListener(self.buffer)

    def lookup(self, data):
        if data.frame_id == "base_link":
            return RigidTransform(), None
        try:
            stamp = rospy.Time(data.stamp_ns//1000000000, data.stamp_ns % 1000000000)
            message = self.buffer.lookup_transform("base_link", data.frame_id, stamp, rospy.Duration(0))
            t, q = message.transform.translation, message.transform.rotation
            return RigidTransform((t.x, t.y, t.z), (q.x, q.y, q.z, q.w)), None
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException, ValueError) as error:
            return None, "Нет TF {} → base_link: {}".format(data.frame_id, str(error).splitlines()[0])

    def close(self):
        self.listener.unregister()
