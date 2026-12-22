#!/usr/bin/env bash
set -eo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
source /opt/ros/noetic/setup.bash
export PYTHONPATH="$project_root/apps${PYTHONPATH:+:$PYTHONPATH}"
export ROS_LOG_DIR="$project_root/evidence/panel-ros-logs"
cd "$project_root"
mkdir -p evidence/perspective "$ROS_LOG_DIR"
exec 8>"$project_root/evidence/panel.lock"
if ! flock -n 8; then echo 'Close the ordinary panel before perspective checks.' >&2; exit 1; fi
python3 -m unittest discover -s tests -p 'test_panel_*.py' -v > evidence/perspective/unit-tests.txt 2>&1
timeout --signal=INT --kill-after=5 130 python3 -u tests/verify_perspective_live.py > evidence/perspective/live-console.txt 2>&1
