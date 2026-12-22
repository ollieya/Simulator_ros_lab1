#!/usr/bin/env bash
# Three separate stationary real fixtures, never a continuous route claim.
set -uo pipefail
cd "$(dirname "$0")/.."
if pgrep -x gzserver >/dev/null;then echo 'Stop main Gazebo first' >&2;exit 1;fi
out="$PWD/evidence/autorace_mission/three_zones"
mkdir -p "$out"
export ROS_LAB_LOCALIZATION_FIXTURE_ROOT="$out/fixture"
export ROS_LOG_DIR="$out/ros-logs"
run_zone() {
 zone="$1";shift
 bash scripts/run_localization_fixture.sh "$@" > "$out/$zone-world-console.txt" 2>&1 &
 launch_pid=$!
 if ! timeout --signal=INT --kill-after=5 60 bash scripts/mission_env.sh python3 scripts/wait_localization_fixture.py > "$out/$zone-ready-console.txt" 2>&1;then return 1;fi
 timeout --signal=INT --kill-after=8 115 bash scripts/mission_env.sh python3 tests/verify_localization_live.py --name "fixture_$zone" --zone "$zone" --seconds 15 --output-root "$out" ${zone_options:-} > "$out/$zone-console.txt" 2>&1
 code=$?
 echo "$zone $code" | tee -a "$out/exit-codes.txt"
 bash scripts/stop_localization_fixture.sh || return 1
 wait "$launch_pid" || true
 (( code == 0 ))
}
trap 'bash scripts/stop_localization_fixture.sh' EXIT
zone_options='';run_zone light x_pos:=0.55 y_pos:=-1.95 yaw_pos:=0 || exit 1
zone_options='--safety';run_zone parking x_pos:=-0.01 y_pos:=1.95 yaw_pos:=0 || exit 1
zone_options='';run_zone stop x_pos:=-2.10 y_pos:=1.04 yaw_pos:=0 || exit 1
