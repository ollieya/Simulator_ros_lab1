#!/usr/bin/env bash
set -eo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
source /opt/ros/noetic/setup.bash
export PYTHONPATH="$project_root/apps${PYTHONPATH:+:$PYTHONPATH}"
cd "$project_root"
mkdir -p evidence/panel
exec 8>"$project_root/evidence/panel.lock"
if ! flock -n 8; then echo 'Close the running panel before the motion test.' >&2; exit 1; fi
timeout --signal=INT --kill-after=5 85 python3 -u tests/verify_manual_gazebo.py "$@" > evidence/panel/manual-console.txt 2>&1
