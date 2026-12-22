#!/usr/bin/env bash
set -eo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
source /opt/ros/noetic/setup.bash
export PYTHONPATH="$project_root/apps${PYTHONPATH:+:$PYTHONPATH}"
cd "$project_root"
python3 scripts/capture_perspective.py
python3 scripts/calibrate_perspective.py
python3 scripts/measure_perspective.py
