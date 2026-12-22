#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source /opt/ros/noetic/setup.bash
source catkin_ws/devel/setup.bash
export PYTHONPATH="$PWD/apps${PYTHONPATH:+:$PYTHONPATH}"
export ROS_LOG_DIR="${ROS_LOG_DIR:-$PWD/evidence/autorace_mission/ros-logs}"
export ROS_LAB_EVIDENCE_ROOT="${ROS_LAB_EVIDENCE_ROOT:-$PWD/evidence/autorace_mission/regressions}"
mkdir -p "$ROS_LOG_DIR"
exec 8>evidence/panel.lock
flock -n 8 || exit 1
exec "$@"
