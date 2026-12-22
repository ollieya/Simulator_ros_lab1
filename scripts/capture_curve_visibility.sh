#!/usr/bin/env bash
# Independent initial poses, one stock Gazebo world at a time. Read-only observer.
set -euo pipefail
cd "$(dirname "$0")/.."
out="$PWD/evidence/autorace_curve_visibility"
mkdir -p "$out"
if [[ ! -e "$out/stations.tsv" ]]; then
    /usr/bin/python3 - <<'PY' > "$out/stations.tsv"
import json
import math
from pathlib import Path

g = json.loads(Path("evidence/autorace_curve/course_geometry.json").read_text())
radius = g["radius_midpoints_equal_tangent_m"]
cx, cy = (sum(a)/2 for a in zip(*g["fitted_circle_centers_m"]))
initial_yaw = g["world_yaw_rad"] + math.pi
stations = [("00_before_20cm", 0, -.20), ("01_before_6cm", 0, -.06), ("02_entry", 0, 0),
            ("03_arc_15", 15, 0), ("04_arc_30", 30, 0), ("05_arc_45", 45, 0),
            ("06_arc_60", 60, 0), ("07_arc_75", 75, 0), ("08_arc_90", 90, 0),
            ("09_exit_7cm", 90, .07)]
for name, degrees, straight in stations:
    turn = math.radians(degrees)
    yaw = initial_yaw + turn
    x = cx + radius*math.sin(yaw) + straight*math.cos(yaw)
    y = cy - radius*math.cos(yaw) + straight*math.sin(yaw)
    print(f"{name}\t{degrees}\t{straight+radius*turn:.8f}\t{x:.8f}\t{y:.8f}\t{yaw:.8f}")
PY
fi
station() (
    name="$1" x="$2" y="$3" yaw="$4"
    if pgrep -x gzserver >/dev/null; then
        echo "Gazebo is already running; stop the existing world first" >&2
        exit 1
    fi
    dir="$out/$name"
    mkdir -p "$dir"
    export ROS_LOG_DIR="$dir/ros-logs"
    printf '\n=== %s %s ===\n' "$name" "$(date -Is)" >> "$dir/launch.log"
    bash scripts/run.sh gui:=false "x_pos:=$x" "y_pos:=$y" "yaw_pos:=$yaw" >> "$dir/launch.log" 2>&1 &
    server=$!
    trap 'kill -INT "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
    # Await the stock scenario's delayed spawn and optical initialization.
    sleep 25
    kill -0 "$server" || exit 1
    timeout --signal=INT --kill-after=8 80 bash scripts/mission_env.sh /usr/bin/python3 \
        tests/capture_autorace_curve.py "$name" --output-root "$out" >> "$dir/capture.log" 2>&1
)
while IFS=$'\t' read -r name _deg _path x y yaw; do
    [[ -e "$out/$name/stationary.json" ]] && continue
    printf 'START %s\n' "$name"
    if station "$name" "$x" "$y" "$yaw"; then
        printf '%s 0\n' "$name" | tee -a "$out/capture-results.txt"
    else
        result=$?
        printf '%s %s\n' "$name" "$result" | tee -a "$out/capture-results.txt"
        tail -20 "$out/$name/capture.log"
        exit "$result"
    fi
done < "$out/stations.tsv"
