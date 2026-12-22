#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
if pgrep -x gzserver >/dev/null; then echo 'Stop the existing Gazebo first' >&2; exit 1; fi
source /opt/ros/noetic/setup.bash
source catkin_ws/devel/setup.bash
export LIBGL_ALWAYS_SOFTWARE=1
export ROS_LOG_DIR="${ROS_LOG_DIR:-$PWD/evidence/localization/fixture-ros-logs}"
mkdir -p "$ROS_LOG_DIR"
exec 9>evidence/simulation.lock
flock -n 9 || exit 1
python3 scripts/prepare_localization_fixture.py
fixture_root="${ROS_LAB_LOCALIZATION_FIXTURE_ROOT:-$PWD/evidence/localization/fixture}"
exec roslaunch "$PWD/launch/localization_test.launch" "fixture_world:=$fixture_root/fixture.world" "$@"
