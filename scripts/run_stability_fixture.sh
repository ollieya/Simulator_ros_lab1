#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
if pgrep -x gzserver >/dev/null; then echo 'Stop the existing Gazebo first' >&2; exit 1; fi
source /opt/ros/noetic/setup.bash
source catkin_ws/devel/setup.bash
export LIBGL_ALWAYS_SOFTWARE=1
export ROS_LOG_DIR="$PWD/evidence/navigation_stability/fixture-ros-logs"
mkdir -p "$ROS_LOG_DIR"
exec 9>evidence/simulation.lock
flock -n 9 || exit 1
python3 scripts/prepare_navigation_fixture.py --output evidence/navigation_stability/fixture
exec roslaunch "$PWD/launch/lane_controller_test.launch" world_name:="$PWD/evidence/navigation_stability/fixture/fixture.world"
