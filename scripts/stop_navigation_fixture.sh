#!/usr/bin/env bash
set -eo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
target="$project_root/launch/lane_controller_test.launch"
mapfile -t fixture_pids < <(ps -eo pid=,args= | awk -v target="$target" '$2=="/usr/bin/python3" && $3=="/opt/ros/noetic/bin/roslaunch" && $4==target {print $1}')
if ((${#fixture_pids[@]})); then kill -INT "${fixture_pids[@]}"; fi
for ((i=0;i<100;i++)); do
  alive=false
  for pid in "${fixture_pids[@]}"; do if kill -0 "$pid" 2>/dev/null; then alive=true; fi; done
  if ! pgrep -x gzserver >/dev/null && [[ "$alive" == false ]]; then exit 0; fi
  sleep .2
done
echo 'Gazebo still stopping; do not start another instance.' >&2
exit 1
