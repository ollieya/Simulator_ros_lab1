#!/usr/bin/env bash
set -eo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
source /opt/ros/noetic/setup.bash
if [[ -f "$project_root/catkin_ws/devel/setup.bash" ]]; then
  source "$project_root/catkin_ws/devel/setup.bash"
fi
export PYTHONPATH="$project_root/apps${PYTHONPATH:+:$PYTHONPATH}"
export ROS_LOG_DIR="$project_root/evidence/panel-ros-logs"
mkdir -p "$ROS_LOG_DIR"
exec 8>"$project_root/evidence/panel.lock"
if ! flock -n 8; then
  echo 'A control panel for this project is already running.' >&2
  exit 1
fi
# This script starts only the panel. It never starts Gazebo or roscore.
cd "$project_root"
exec /usr/bin/python3 -m robot_panel "$@"
