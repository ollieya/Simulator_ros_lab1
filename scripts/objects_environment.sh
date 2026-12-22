#!/usr/bin/env bash
# Private test master and Gazebo transport: never shares the working mission.
set -eo pipefail
cd "$(dirname "$0")/.."
source /opt/ros/noetic/setup.bash
source catkin_ws/devel/setup.bash
export ROS_MASTER_URI=http://localhost:11719
export GAZEBO_MASTER_URI=http://localhost:11759
export LIBGL_ALWAYS_SOFTWARE=1
export ROS_LOG_DIR="$PWD/evidence/objects/ros-logs"
export PYTHONPATH="$PWD/apps${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$ROS_LOG_DIR"
exec "$@"
