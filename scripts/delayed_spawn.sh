#!/usr/bin/env bash
# Optional STARTUP experiment only: let the original mission decorate the world
# before camera sensor initialization. Never used as a driving maneuver/timer.
set -eo pipefail
delay_s="$1";shift
[[ "$delay_s" =~ ^[0-9]+$ ]] && (( delay_s <= 60 )) || exit 2
if (( delay_s > 0 ));then sleep "$delay_s";fi
exec "$@"
