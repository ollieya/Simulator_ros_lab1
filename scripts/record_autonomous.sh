#!/usr/bin/env bash
# Full physical run; checkpoint placement is used only by separate fixture tests.
set -eo pipefail
cd "$(dirname "$0")/.."
out="${1:-evidence/defense_final}"
mkdir -p "$out"
[[ ! -e "$out/run" ]] || { echo "Output already contains a run: $out"; exit 1; }
bash scripts/stop_panel.sh
bash scripts/stop.sh
source /opt/ros/noetic/setup.bash
source catkin_ws/devel/setup.bash
export PYTHONPATH="$PWD/apps:$PYTHONPATH"
export ROS_MASTER_URI=http://127.0.0.1:11772
export GAZEBO_MASTER_URI=http://127.0.0.1:11773
export GAZEBO_IP=127.0.0.1
export ROS_LOG_DIR="$PWD/$out/ros"
bash scripts/run.sh full_route_trial:=true scan_rate_hz:=10 front_env_texture_size:=256 > "$out/launch.log" 2>&1 &
launch=$!
recorder=''
cleanup() {
  if [[ -n "$recorder" ]]; then kill -INT "$recorder" 2>/dev/null || true; wait "$recorder" || true; fi
  kill -INT "$launch" 2>/dev/null || true
  wait "$launch" || true
}
trap cleanup EXIT
for i in $(seq 1 100); do
  kill -0 "$launch" || exit 1
  if rosservice list 2>/dev/null | grep -q /gazebo/spawn_sdf_model; then break; fi
  sleep 1
done
rosrun gazebo_ros spawn_model -sdf -file evidence/panel_redesign/overview.sdf -model defense_overview > "$out/camera.log" 2>&1
/usr/bin/python3 evidence/panel_redesign/record_overview.py "$out" > "$out/record.log" 2>&1 &
recorder=$!
for i in $(seq 1 60); do
  [[ -e "$out/first_frame.png" ]] && break
  kill -0 "$recorder" || exit 1
  sleep 1
done
[[ -e "$out/first_frame.png" ]] || exit 1
set +e
/usr/bin/python3 -u tests/verify_teaching_mission_live.py "$out/run" --stock --max-wall 3600 --stall-wall 150 > "$out/mission.log" 2>&1
result=$?
set -e
kill -INT "$recorder"; wait "$recorder"; recorder=''
ffmpeg -hide_banner -loglevel error -i "$out/autonomous_full.avi" -vf 'crop=640:640:160:160,scale=960:960' -c:v libx264 -preset fast -crf 22 -pix_fmt yuv420p -movflags +faststart -y "$out/autonomous_full.mp4"
duration=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$out/autonomous_full.mp4")
fast_duration=$(/usr/bin/python3 -c 'import sys; print(float(sys.argv[1])/8)' "$duration")
ffmpeg -hide_banner -loglevel error -i "$out/autonomous_full.mp4" -vf 'setpts=(PTS-STARTPTS)/8,fps=25' -t "$fast_duration" -an -c:v libx264 -preset fast -crf 23 -movflags +faststart -y "$out/autonomous_8x.mp4"
echo "$result" > "$out/exit_code.txt"
exit "$result"
