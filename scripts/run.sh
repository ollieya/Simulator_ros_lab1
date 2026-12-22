#!/usr/bin/env bash
set -eo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
source /opt/ros/noetic/setup.bash
if [[ ! -f "$project_root/catkin_ws/devel/setup.bash" ]]; then
  echo 'Workspace is not built. Run: bash scripts/build.sh' >&2
  exit 1
fi
source "$project_root/catkin_ws/devel/setup.bash"
# WSLg D3D12 on this PC corrupts the official wide-angle camera image.
# Process-local Mesa software rendering fixes it without changing ROBOTIS files.
export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
# Keep software rendering from occupying all WSL CPUs while ROS processes camera frames.
export LP_NUM_THREADS="${LP_NUM_THREADS:-2}"
export GAZEBO_MODEL_PATH="$project_root/catkin_ws/src/turtlebot3_simulations/turtlebot3_gazebo/models${GAZEBO_MODEL_PATH:+:$GAZEBO_MODEL_PATH}"
export ROS_LOG_DIR="${ROS_LOG_DIR:-$project_root/evidence/ros-logs}"
mkdir -p "$ROS_LOG_DIR"
exec 9>"$project_root/evidence/simulation.lock"
if ! flock -n 9; then
  echo 'This project is already running or still shutting down. Wait before restarting.' >&2
  exit 1
fi
if pgrep -x gzserver >/dev/null; then
  echo 'Gazebo is already running. Stop it before starting AutoRace 2020.' >&2
  exit 1
fi
exec roslaunch "$project_root/launch/autorace_stage1.launch" "$@"
