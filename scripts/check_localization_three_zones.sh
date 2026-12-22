#!/usr/bin/env bash
# Main Gazebo must be stopped before invoking. Each placement is a separate
# stationary physical experiment, not a continuous route or main mission visit.
set -uo pipefail
cd "$(dirname "$0")/.."
if pgrep -x gzserver >/dev/null;then echo 'Stop main Gazebo first' >&2;exit 1;fi
run_zone() {
 zone="$1";shift
 bash scripts/run_localization_fixture.sh "$@" > "evidence/localization/final-fixture-$zone-console.txt" 2>&1 &
 launch_pid=$!
 if ! timeout --signal=INT --kill-after=5 55 bash scripts/localization_env.sh python3 scripts/wait_localization_fixture.py > "evidence/localization/final-fixture-$zone-ready.txt" 2>&1;then exit 1;fi
 echo "Running final fixture $zone"
 if timeout --signal=INT --kill-after=8 100 bash scripts/localization_env.sh python3 tests/verify_localization_live.py --name "fixture_${zone}_final" --zone "$zone" --seconds 15 ${zone_options:-} > "evidence/localization/final-$zone-console.txt" 2>&1;then code=0;else code=$?;fi
 echo "$zone $code" | tee -a evidence/localization/three-zone-exit-codes.txt
 bash scripts/stop_localization_fixture.sh || exit 1
 wait "$launch_pid" || true
}
trap 'bash scripts/stop_localization_fixture.sh' EXIT
zone_options='';run_zone light x_pos:=0.55 y_pos:=-1.95 yaw_pos:=0
zone_options='--safety';run_zone parking x_pos:=-0.01 y_pos:=1.95 yaw_pos:=0
zone_options='';run_zone stop x_pos:=-2.10 y_pos:=1.04 yaw_pos:=0
