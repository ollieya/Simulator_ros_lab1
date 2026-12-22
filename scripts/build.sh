#!/usr/bin/env bash
set -eo pipefail
source /opt/ros/noetic/setup.bash
cd "$(dirname "$0")/../catkin_ws"
catkin_make -j2 -l2 -DCMAKE_BUILD_TYPE=Release \
  '-DCATKIN_WHITELIST_PACKAGES=turtlebot3_msgs;turtlebot3_description;turtlebot3_gazebo;turtlebot3_autorace_core;ros_lab1_sim'
