#!/usr/bin/env bash
set -eo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
source /opt/ros/noetic/setup.bash
export PYTHONPATH="$project_root/apps${PYTHONPATH:+:$PYTHONPATH}"
export ROS_LOG_DIR="$project_root/evidence/panel-ros-logs"
cd "$project_root"
mkdir -p evidence/encoder_sync "$ROS_LOG_DIR"
exec 8>"$project_root/evidence/panel.lock"
if ! flock -n 8; then echo 'Close the ordinary panel before diagnosis.' >&2; exit 1; fi
timeout --signal=INT --kill-after=5 45 python3 -u tests/diagnose_encoder_clock.py > evidence/encoder_sync/diagnose-console.txt 2>&1
