#!/bin/bash
# Usage:  ~/run_press_trial.sh ID DIAMETER MODE OUTROOT     MODE = pull or nopull
set -u
if [ $# -lt 4 ]; then echo "usage: ~/run_press_trial.sh ID DIAMETER pull|nopull OUTROOT"; exit 1; fi
ID=$1; DIAM=$2; MODE=$3; OUT=$4
PY=/usr/share/bin/xensegui/bin/python3
DIR=$HOME/grasp_dataset/standalone
mkdir -p "$OUT" || exit 1
FREE=$(df -BG --output=avail "$OUT" | tail -1 | tr -dc '0-9')
echo "Free space on $OUT: ${FREE} GB"
if [ "$FREE" -lt 25 ]; then echo "Less than 25 GB free - stop here."; exit 1; fi
echo "Flushing earlier writes to disk (sync) ..."
sync
while true; do
  DK=$(awk '/^Dirty:/{print $2}' /proc/meminfo)
  [ "$DK" -lt 100000 ] && break
  echo "  still writing: Dirty = $DK kB, waiting 5 s"; sleep 5
done
echo "Disk ready."
if [ "$MODE" = "pull" ]; then
  NOTE="foam press from top on stick, slow ramp, constant grip pose"
  echo ">>> $ID ($DIAM mm) PRESS trial: ENTER only twice - at hand-off, and after the drop."
elif [ "$MODE" = "nopull" ]; then
  NOTE="no-press control, nobody touches the berry"
  echo ">>> $ID ($DIAM mm) NO-PRESS control: ENTER only once at hand-off, then touch NOTHING until the script ends."
else
  echo "MODE must be pull or nopull"; exit 1
fi
cd "$DIR" || exit 1
"$PY" unified_grasp_capture_v6_32.py grape_press --mode "$MODE" --load-method other \
  --window 40 --target-force 2.5 --gpu --out-root "$OUT" \
  --berry-id "$ID" --diameter-mm "$DIAM" --note "$NOTE"
echo "=== finished $ID - check the QC line above ==="
