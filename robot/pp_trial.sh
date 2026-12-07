#!/bin/bash
# usage: ~/pp_trial.sh <L|LR|S|F> <grape_id> <diameter_mm> [slow|medium|fast] [extra args]
COND=$1; ID=$2; D=$3; SPEED=${4:-medium}; shift 4 2>/dev/null || shift $#
[ -z "$D" ] && { echo "usage: ~/pp_trial.sh <L|LR|S|F> <grape_id> <diameter_mm> [slow|medium|fast]"; exit 1; }
case $COND in
  L)  CTRL="--regrasp none    --target-force 1.0" ;;
  LR) CTRL="--regrasp stick   --target-force 1.0" ;;
  S)  CTRL="--regrasp sensing --f-sense 2.2" ;;
  F)  CTRL="--regrasp none    --target-force 3.0" ;;
  *)  echo "condition must be L, LR, S or F"; exit 1 ;;
esac
source /opt/ros/noetic/setup.bash
source ~/manipulator_ws/devel/setup.bash
source ~/leap_ws/devel/setup.bash
OUT=${OUT:-/media/dataset_storage/toy}
/usr/share/bin/xensegui/bin/python3 ~/grasp_dataset/standalone/unified_grasp_capture_v6_33.py grape_pp \
  --mode pickplace --gpu --force-every 1 $CTRL --speed $SPEED --berry-id $ID --diameter-mm $D \
  --note "pp_$COND" --out-root $OUT "$@"
