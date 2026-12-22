#!/usr/bin/env bash
set -eo pipefail
source /opt/ros/noetic/setup.bash
cd "$(dirname "$0")/.."
rosdep check --from-paths \
  catkin_ws/src/turtlebot3/turtlebot3_description \
  catkin_ws/src/turtlebot3_simulations/turtlebot3_gazebo \
  catkin_ws/src/turtlebot3_msgs \
  --ignore-src --rosdistro noetic
for package in gazebo_plugins robot_state_publisher joint_state_publisher xacro; do
  rospack find "$package"
done
