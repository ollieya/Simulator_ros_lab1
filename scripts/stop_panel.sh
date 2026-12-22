#!/usr/bin/env bash
set -eo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
for pid in $(pgrep -f '^/usr/bin/python3 -m robot_panel' || true); do
  process_root="$(readlink "/proc/$pid/cwd" 2>/dev/null || true)"
  if [[ "$process_root" == "$project_root" ]]; then
    kill -INT "$pid"
  fi
done
