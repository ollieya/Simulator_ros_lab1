#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source /opt/ros/noetic/setup.bash
source catkin_ws/devel/setup.bash
export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
export LP_NUM_THREADS="${LP_NUM_THREADS:-2}"
export GAZEBO_MODEL_PATH="$PWD/models:$PWD/catkin_ws/src/turtlebot3_simulations/turtlebot3_gazebo/models${GAZEBO_MODEL_PATH:+:$GAZEBO_MODEL_PATH}"
export ROS_LOG_DIR="${ROS_LOG_DIR:-$PWD/evidence/teaching_track/ros}"
mkdir -p "$ROS_LOG_DIR"
exec 9>evidence/simulation.lock
flock -n 9 || { echo 'An existing launch holds the simulation lock.'; exit 1; }
if pgrep -x gzserver >/dev/null; then echo 'Gazebo is already running.'; exit 1; fi
mode=mission
bay=1
for arg in "$@"; do
    case "$arg" in
        event_mode:=*) mode="${arg#*:=}" ;;
        occupied_bay:=*) bay="${arg#*:=}" ;;
    esac
done
roslaunch launch/lab1_teaching_track.launch "$@" &
world=$!
actor=''
cleanup() {
    if [[ -n "$actor" ]]; then kill -TERM "$actor" 2>/dev/null || true; fi
    kill -TERM "$world" 2>/dev/null || true
    wait "$world" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
for attempt in $(seq 1 30); do
    kill -0 "$world" 2>/dev/null || exit 1
    if rosparam list >/dev/null 2>&1; then break; fi
    sleep .5
done
rosparam list >/dev/null
/usr/bin/python3 scripts/teaching_events.py config/lab1_teaching_track.json "_mode:=$mode" "_occupied_bay:=$bay" &
actor=$!
wait -n "$world" "$actor"
