"""Decode existing ROS readings; no encoder odometry integration."""
import math

WHEEL_NAMES = ("wheel_left_joint", "wheel_right_joint")


def finite(value):
    return float(value) if math.isfinite(value) else None


def wheel_angles(message):
    result = dict.fromkeys(WHEEL_NAMES)
    for name, position in zip(message.name, message.position):
        if name in result:
            result[name] = finite(position)
    return result


def quaternion_yaw(q):
    norm = math.sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w)
    if math.isfinite(norm) and norm > 1e-12:
        x, y, z, w = (v/norm for v in (q.x, q.y, q.z, q.w))
        return math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    return None


def odometry_readings(message):
    pose, velocity = message.pose.pose, message.twist.twist
    yaw = quaternion_yaw(pose.orientation)
    return {"x": finite(pose.position.x), "y": finite(pose.position.y),
            "heading_deg": math.degrees(yaw) if yaw is not None else None,
            "linear": finite(velocity.linear.x), "angular": finite(velocity.angular.z)}
