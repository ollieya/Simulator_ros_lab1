#!/usr/bin/env bash
# Sequential repeat runs, with separate evidence; never two panels/publishers.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p evidence/navigation_stability/regressions
run() {
  name="$1"; shift
  echo "Running $name"
  if timeout --signal=INT --kill-after=8 180 bash scripts/stability_env.sh "$@" > "evidence/navigation_stability/regressions/$name-console.txt" 2>&1; then result=0; else result=$?; fi
  echo "$name $result" | tee -a evidence/navigation_stability/regressions/exit-codes.txt
}
run encoder_sync python3 tests/verify_encoder_sync_live.py --motion
run images python3 tests/verify_images_live.py
run perspective python3 tests/verify_perspective_live.py
run lanes python3 tests/verify_lanes_live.py --motion
run objects python3 tests/verify_objects_live.py
run lidar python3 tests/verify_lidar_live.py --motion
run manual python3 tests/verify_manual_gazebo.py
run layouts python3 tests/verify_panel_live.py --objects --navigation --output evidence/navigation_stability/regressions/layouts
run offline env ROS_MASTER_URI=http://127.0.0.1:11399 python3 tests/verify_panel_live.py --offline --objects --navigation --output evidence/navigation_stability/regressions/offline
run unit python3 -m unittest discover -s tests -p 'test_panel_*.py' -v
