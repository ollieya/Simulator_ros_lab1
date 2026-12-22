#!/usr/bin/env bash
# Run after return_to_regression_straight.py; keep first failures intact.
set -uo pipefail
cd "$(dirname "$0")/.."
export ROS_LAB_EVIDENCE_ROOT="$PWD/evidence/navigation_stability/regressions/repeat"
mkdir -p "$ROS_LAB_EVIDENCE_ROOT"
run() {
  name="$1"; shift
  echo "Running repeat $name"
  if timeout --signal=INT --kill-after=8 180 bash scripts/stability_env.sh "$@" > "$ROS_LAB_EVIDENCE_ROOT/$name-console.txt" 2>&1; then result=0; else result=$?; fi
  echo "$name $result" | tee -a "$ROS_LAB_EVIDENCE_ROOT/exit-codes.txt"
}
run lanes python3 tests/verify_lanes_live.py --motion
run images python3 tests/verify_images_live.py
run manual python3 tests/verify_manual_gazebo.py
run encoder_sync python3 tests/verify_encoder_sync_live.py --motion
