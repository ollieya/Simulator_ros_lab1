#!/usr/bin/env bash
set -eo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_root"
source /opt/ros/noetic/setup.bash
source catkin_ws/devel/setup.bash
export PYTHONPATH="$project_root/apps${PYTHONPATH:+:$PYTHONPATH}"
export ROS_LOG_DIR="$project_root/evidence/objects/panel-ros-logs"
mkdir -p "$ROS_LOG_DIR"
exec 8>"$project_root/evidence/panel.lock"
if ! flock -n 8; then echo 'Close the ordinary panel before object checks.' >&2; exit 1; fi
if [[ "${1:-}" == '--layouts' ]]; then
  timeout --signal=INT --kill-after=5 80 python3 -u tests/verify_panel_live.py --objects --output evidence/objects/panel-regression > evidence/objects/layout-console.txt 2>&1
  ROS_MASTER_URI=http://127.0.0.1:11399 timeout --signal=INT --kill-after=5 80 python3 -u tests/verify_panel_live.py --offline --objects --output evidence/objects/panel-offline > evidence/objects/offline-console.txt 2>&1
  exit 0
fi
python3 -m unittest discover -s tests -p 'test_panel_*.py' -v > evidence/objects/unit-tests.txt 2>&1
timeout --signal=INT --kill-after=5 160 python3 -u tests/verify_objects_live.py > evidence/objects/live-console.txt 2>&1
