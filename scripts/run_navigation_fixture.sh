#!/usr/bin/env bash
set -eo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_root"
# Explicitly refuse coexistence with any Gazebo server or the ordinary launch.
if pgrep -x gzserver >/dev/null; then echo 'Stop the main simulation first. No second Gazebo is allowed.' >&2; exit 1; fi
source /opt/ros/noetic/setup.bash
source catkin_ws/devel/setup.bash
export LIBGL_ALWAYS_SOFTWARE=1
export ROS_LOG_DIR="$project_root/evidence/navigation/fixture-ros-logs"
mkdir -p "$ROS_LOG_DIR"
exec 9>evidence/simulation.lock
if ! flock -n 9; then echo 'Another project simulation still owns the lock.' >&2; exit 1; fi
python3 scripts/prepare_navigation_fixture.py
exec roslaunch "$project_root/launch/lane_controller_test.launch"
