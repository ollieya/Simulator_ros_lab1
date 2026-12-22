#!/usr/bin/env bash
set -eo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_root"
source /opt/ros/noetic/setup.bash
source catkin_ws/devel/setup.bash
export PYTHONPATH="$project_root/apps${PYTHONPATH:+:$PYTHONPATH}"
export ROS_LOG_DIR="$project_root/evidence/navigation/ros-logs"
mkdir -p "$ROS_LOG_DIR"
exec 8>"$project_root/evidence/panel.lock"
if ! flock -n 8; then echo 'Close the other panel before navigation checks.' >&2; exit 1; fi
if [[ "${1:-}" == '--emergency-main' ]]; then
  timeout --signal=INT --kill-after=5 110 python3 -u tests/verify_navigation_safety.py --main --estop-only --name emergency_main > evidence/navigation/emergency-console.txt 2>&1
elif [[ "${1:-}" == '--layouts' ]]; then
  timeout --signal=INT --kill-after=5 80 python3 -u tests/verify_panel_live.py --objects --navigation --output evidence/navigation/panel-regression > evidence/navigation/layout-console.txt 2>&1
  ROS_MASTER_URI=http://127.0.0.1:11399 timeout --signal=INT --kill-after=5 80 python3 -u tests/verify_panel_live.py --offline --objects --navigation --output evidence/navigation/panel-offline > evidence/navigation/offline-console.txt 2>&1
elif [[ "${1:-}" == '--correction-main' ]]; then
  timeout --signal=INT --kill-after=5 100 python3 -u tests/verify_navigation_correction.py --return-distance .1 > evidence/navigation/correction-console.txt 2>&1
elif [[ "${1:-}" == '--safety-main' ]]; then
  timeout --signal=INT --kill-after=5 110 python3 -u tests/verify_navigation_safety.py --main --name safety_main_verified > evidence/navigation/safety-verified-console.txt 2>&1
elif [[ "${1:-}" == '--unit' ]]; then
  python3 -m unittest discover -s tests -p 'test_panel_*.py' -v > evidence/navigation/unit-tests.txt 2>&1
else
  python3 -u tests/verify_navigation_live.py "$@"
fi
