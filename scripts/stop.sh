#!/usr/bin/env bash
set -eo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
target="$project_root/launch/autorace_stage1.launch"
# Match the exact launch argument; never stop unrelated ROS work.
mapfile -t launch_pids < <(ps -eo pid=,args= | awk -v target="$target" \
  '$2 == "/usr/bin/python3" && $3 == "/opt/ros/noetic/bin/roslaunch" && $4 == target {print $1}')
if (( ${#launch_pids[@]} == 0 )); then
  echo 'This project has no running roslaunch process.'
  exit 0
fi
kill -INT "${launch_pids[@]}"
for ((i=0; i<100; i++)); do
  alive=false
  for pid in "${launch_pids[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then alive=true; fi
  done
  if [[ "$alive" == false ]]; then echo 'Simulation stopped.'; exit 0; fi
  sleep 0.2
done
echo 'roslaunch is still stopping; inspect its log before restarting.' >&2
exit 1
