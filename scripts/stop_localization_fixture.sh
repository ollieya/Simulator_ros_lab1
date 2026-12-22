#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
target="$PWD/launch/localization_test.launch"
mapfile -t ids < <(ps -eo pid=,args= | awk -v t="$target" '$2=="/usr/bin/python3" && $3=="/opt/ros/noetic/bin/roslaunch" && $4==t {print $1}')
if ((${#ids[@]})); then kill -INT "${ids[@]}";fi
for ((i=0;i<100;i++));do
 alive=false
 for pid in "${ids[@]}";do if kill -0 "$pid" 2>/dev/null;then alive=true;fi;done
 if ! pgrep -x gzserver >/dev/null && [[ "$alive" == false ]];then exit 0;fi
 sleep .2
done
echo 'Gazebo still stopping; do not start another instance' >&2;exit 1
