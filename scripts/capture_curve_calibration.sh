#!/usr/bin/env bash
# Resume the calibration matrix in bounded batches, with a fresh Gazebo per batch.
set -uo pipefail
cd "$(dirname "$0")/.."
out="$PWD/evidence/autorace_curve_calibration"
mkdir -p "$out/stations"
count() {
    /usr/bin/python3 -c 'from pathlib import Path; print(sum(1 for _ in Path("evidence/autorace_curve_calibration/stations").glob("*/stationary.json")))'
}
run_batch() (
    if pgrep -x gzserver >/dev/null; then
        echo 'Gazebo is already running'
        exit 1
    fi
    export ROS_LOG_DIR="$out/ros-logs-$1"
    bash scripts/run.sh gui:=false spawn_delay_s:=10 >> "$out/launch-$1.log" 2>&1 &
    server=$!
    trap 'kill -INT "$server" 2>/dev/null; wait "$server" 2>/dev/null' EXIT
    sleep 4
    kill -0 "$server" || exit 1
    timeout --signal=TERM --kill-after=8 100 bash scripts/mission_env.sh /usr/bin/python3 -u \
        tests/capture_curve_offsets.py --batch 6
)
for i in $(seq 1 7); do
    before=$(count)
    [[ "$before" -eq 39 ]] && exit 0
    batch="$(date +%s)-$i"
    run_batch "$batch" 2>&1 | tee -a "$out/capture-results.txt"
    status=${PIPESTATUS[0]}
    after=$(count)
    echo "BATCH $batch status=$status $before to $after" | tee -a "$out/capture-results.txt"
    [[ "$after" -le "$before" ]] && exit 1
done
[[ "$(count)" -eq 39 ]]
