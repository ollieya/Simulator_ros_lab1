#!/usr/bin/env bash
# Run against an ordinary fresh default launch, with mission disabled by default.
set -uo pipefail
cd "$(dirname "$0")/.."
out=evidence/autorace_mission/regressions
mkdir -p "$out"
run() {
 name="$1";shift
 echo "START $name"
 timeout --signal=INT --kill-after=8 180 bash scripts/mission_env.sh python3 "$@" > "$out/$name-console.txt" 2>&1
 code=$?
 echo "$name $code" | tee -a "$out/exit-codes.txt"
 if (( code != 0 ));then tail -n 18 "$out/$name-console.txt";return 1;fi
}
run perspective tests/verify_perspective_live.py || exit 1
run images tests/verify_images_live.py || exit 1
run objects tests/verify_objects_live.py || exit 1
run lanes tests/verify_lanes_live.py --motion || exit 1
run manual tests/verify_manual_gazebo.py || exit 1
run encoder_sync tests/verify_encoder_sync_live.py --motion || exit 1
run lidar tests/verify_lidar_live.py --motion || exit 1
run layouts_online tests/verify_panel_live.py --objects --navigation --output "$out/layouts_online" || exit 1
ROS_MASTER_URI=http://127.0.0.1:11399 run layouts_offline tests/verify_panel_live.py --offline --output "$out/layouts_offline" || exit 1
