#!/bin/bash
# usage: ~/grape_trial.sh <ID> <diameter_mm>     e.g. ~/grape_trial.sh G25c 25
trap 'true' QUIT INT
ID=$1; D=$2
if [ -z "$ID" ] || [ -z "$D" ]; then echo "usage: ~/grape_trial.sh G25c 25"; exit 1; fi
source /opt/ros/noetic/setup.bash; source ~/leap_ws/devel/setup.bash; source ~/catkin_ws/devel/setup.bash
cd ~/grasp_dataset/standalone
/usr/share/bin/xensegui/bin/python3 unified_grasp_capture_v6_32.py grape --mode release --gpu --force-every 1 \
  --released-s 25 --berry-id "$ID" --diameter-mm "$D" --note "cross_mark" --out-root "${OUT:-/home/asra/grape_trials}"
pkill -9 -f unified_grasp_capture 2>/dev/null; sleep 1
echo; echo ">>> Checking trial ..."
/usr/share/bin/xensegui/bin/python3 ~/check_trial.py "$(ls -d ${OUT:-/home/asra/grape_trials}/grape/trial_*/ | sort | tail -1)"
xdg-open "$(ls -t /tmp/check_trial_*.jpg | head -1)" >/dev/null 2>&1 &
T=$(ls -d ${OUT:-/home/asra/grape_trials}/grape/trial_*/ | sort | tail -1)
N=$(ls "$T"/camera_cam1 "$T"/camera_cam2 2>/dev/null | wc -l)
if [ "$N" -lt 10 ]; then rm -rf "$T"; echo "ABORTED trial (no camera frames) -> deleted. Replug thumb sensor if this repeats, then run again with the SAME ID."; exit 0; fi
echo
read -p "Keep $ID ($T)? [y = keep / n = DELETE]: " a
if [ "$a" = "n" ]; then rm -rf "$T"; echo "DELETED $T"; else echo "KEPT $T"; fi
df -h ~ | tail -1
