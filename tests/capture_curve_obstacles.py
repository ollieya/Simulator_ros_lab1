"""Volume targets in the isolated R=2 m scene. No wheel commands."""
import json
from pathlib import Path
import subprocess
import sys
import time

import rospy
import rosgraph
from gazebo_msgs.srv import DeleteModel, SpawnModel
from geometry_msgs.msg import Pose
from sensor_msgs.msg import JointState


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"evidence/autorace_curve_calibration/lidar_fixture"
CASES = [("clear", None), ("in_corridor", (.24, -.025, .30)),
         ("outside_corridor", (.24, .32, .30)), ("low", (.24, -.025, .04)),
         ("near_clip", (.096, -.025, .30))]


def main():
    rospy.init_node("curve_obstacle_fixture", anonymous=True)
    if not rospy.get_param("/navigation_fixture", False):
        raise RuntimeError("This experiment requires the isolated fixture")
    master = rosgraph.Master(rospy.get_name())
    rospy.wait_for_message("/joint_states", JointState, 30)
    spawn = rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)
    remove = rospy.ServiceProxy("/gazebo/delete_model", DeleteModel)
    for name, geometry in CASES:
        if dict(master.getSystemState()[0]).get("/cmd_vel"):
            raise RuntimeError("Unexpected command publisher")
        path = OUT/name
        path.mkdir(parents=True, exist_ok=True)
        if (path/"stationary.json").exists():
            continue
        entity = "curve_target_"+name
        if geometry:
            x, y, height = geometry
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = x, y, height/2
            pose.orientation.w = 1
            sdf = f"""<sdf version="1.6"><model name="{entity}"><static>true</static>
              <link name="target"><collision name="box"><geometry><box><size>.030 .070 {height}</size></box></geometry></collision>
              <visual name="box"><geometry><box><size>.030 .070 {height}</size></box></geometry>
              <material><ambient>.18 .31 .75 1</ambient><diffuse>.18 .31 .75 1</diffuse></material></visual></link></model></sdf>"""
            result = spawn(entity, sdf, "/", pose, "world")
            if not result.success:
                raise RuntimeError(result.status_message)
            (path/"target.sdf").write_text(sdf)
        try:
            time.sleep(.6)
            stamp = rospy.wait_for_message("/joint_states", JointState, 6).header.stamp.to_nsec()
            cmd = [sys.executable, str(ROOT/"tests/capture_autorace_curve.py"), name,
                   "--output-root", str(OUT), "--after-ns", str(stamp),
                   "--expected", "0", "-.025", "0"]
            with (path/"capture.log").open("a", encoding="utf-8") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=45, check=True)
            (path/"target.json").write_text(json.dumps(geometry)+"\n")
            print(name, "captured", flush=True)
        finally:
            if geometry:
                result = remove(entity)
                if not result.success:
                    raise RuntimeError(result.status_message)


if __name__ == "__main__":
    main()
