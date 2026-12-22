#!/usr/bin/env bash
# One ordinary AutoRace world at its default starting pose. No motion flags.
set -uo pipefail
cd "$(dirname "$0")/.."
export QT_QPA_PLATFORM=offscreen
export ROS_LAB_EVIDENCE_ROOT="${ROS_LAB_EVIDENCE_ROOT:-$PWD/evidence/autorace_curve/regressions}"
export ROS_LOG_DIR="${ROS_LOG_DIR:-$ROS_LAB_EVIDENCE_ROOT/ros-logs}"
mkdir -p "$ROS_LAB_EVIDENCE_ROOT"
summary="$ROS_LAB_EVIDENCE_ROOT/exit-codes.txt"
if [[ -e "$summary" ]]; then
    echo 'Choose a new ROS_LAB_EVIDENCE_ROOT for a repeat run.' >&2
    exit 1
fi
failed=0
run() {
    name="$1"
    shift
    echo "START $name"
    timeout --signal=INT --kill-after=8 160 bash scripts/mission_env.sh /usr/bin/python3 "$@" \
        > "$ROS_LAB_EVIDENCE_ROOT/$name-console.txt" 2>&1
    code=$?
    echo "$name $code" | tee -a "$summary"
    if ((code != 0)); then
        tail -n 12 "$ROS_LAB_EVIDENCE_ROOT/$name-console.txt"
        failed=1
    fi
}

run mission tests/verify_mission_live.py --name preview --output-root "$ROS_LAB_EVIDENCE_ROOT"
run perspective tests/verify_perspective_live.py
run images tests/verify_images_live.py
run objects tests/verify_objects_live.py
run lanes tests/verify_lanes_live.py
run encoder_sync tests/verify_encoder_sync_live.py
run lidar tests/verify_lidar_live.py
run localization tests/verify_localization_live.py --name localization_start_light --zone main_light --seconds 8 --output-root "$ROS_LAB_EVIDENCE_ROOT"
run layouts_online tests/verify_panel_live.py --objects --navigation --output "$ROS_LAB_EVIDENCE_ROOT/layouts_online"
ROS_MASTER_URI=http://127.0.0.1:11399 run layouts_offline tests/verify_panel_live.py --offline --output "$ROS_LAB_EVIDENCE_ROOT/layouts_offline"
exit "$failed"
