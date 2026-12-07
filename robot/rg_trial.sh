#!/bin/bash
# usage: ~/rg_trial.sh <target_force_N> <grape_id> <diameter_mm> [extra args]
F=$1; ID=$2; D=$3; shift 3 2>/dev/null || shift $#
[ -z "$D" ] && { echo "usage: ~/rg_trial.sh <force> <grape_id> <diameter_mm>"; exit 1; }
source /opt/ros/noetic/setup.bash
source ~/manipulator_ws/devel/setup.bash
source ~/leap_ws/devel/setup.bash
OUT=${OUT:-/media/dataset_storage/toy}
/usr/share/bin/xensegui/bin/python3 ~/grasp_dataset/standalone/unified_grasp_capture_v6_33.py grape_rg \
  --mode release --gpu --force-every 1 --released-s 25 --regrasp stick --target-force $F --berry-id $ID --diameter-mm $D \
  --note "regrasp_stick" --out-root $OUT "$@"
