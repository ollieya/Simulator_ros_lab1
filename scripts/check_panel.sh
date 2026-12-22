#!/usr/bin/env bash
set -eo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
source /opt/ros/noetic/setup.bash
export PYTHONPATH="$project_root/apps${PYTHONPATH:+:$PYTHONPATH}"
cd "$project_root"
mkdir -p evidence/panel
exec 8>"$project_root/evidence/panel.lock"
if ! flock -n 8; then echo 'Close the running panel before the GUI checks.' >&2; exit 1; fi
python3 -m unittest discover -s tests -p 'test_panel_*.py' -v 2>&1 | tee evidence/panel/unit-tests.txt
if [[ "${1:-}" == '--offline' ]]; then
  export ROS_MASTER_URI=http://127.0.0.1:11399
  timeout 80 python3 -u tests/verify_panel_live.py --offline > evidence/panel/offline-console.txt 2>&1
else
  timeout 80 python3 -u tests/verify_panel_live.py > evidence/panel/live-console.txt 2>&1
fi
