#!/usr/bin/env bash
set -eo pipefail
# Only the unique launch used by objects_environment.sh; never the main mission.
mapfile -t fixture_pids < <(ps -eo pid=,args= | awk '$2 == "/usr/bin/python3" && $3 == "/opt/ros/noetic/bin/roslaunch" && $4 == "launch/objects_test.launch" {print $1}')
if ((${#fixture_pids[@]})); then kill -INT "${fixture_pids[@]}"; fi
