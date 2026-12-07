#!/bin/bash
# usage: ~/rg_loop.sh <force_N> <grape_label> <diameter_mm> [n_runs] [start_run]
F=$1; G=$2; D=$3; N=${4:-10}; S=${5:-1}
FAILED=/media/dataset_storage/toy/grape_rg_failed; mkdir -p $FAILED
for i in $(seq $S $N); do
  echo; echo "========== RUN $i / $N  (grape $G, ${F} N) =========="
  while read -t 0.1 -r _; do :; done
  read -p "Place-ready? ENTER to start run $i, or q to stop: " a; [ "$a" = q ] && break
  for try in 1 2 3; do
    ~/rg_trial.sh $F ${G}_r$i $D --no-cameras 2>&1 | tee /tmp/rg_run.log
    DIR=$(grep -o "Data: [^ ]*" /tmp/rg_run.log | tail -1 | cut -d' ' -f2)
    if grep -q "TRIAL ABORTED" /tmp/rg_run.log; then
      [ -n "$DIR" ] && mv "$DIR" $FAILED/
      if grep -q "sensor rate too low" /tmp/rg_run.log && [ $try -lt 3 ]; then
        echo ">>> sensor rate dip - retrying run $i (try $((try+1))/3) in 3 s"; sleep 3; continue
      fi
    fi
    break
  done
  grep -h "STICK ALARM\|CAUGHT\|DROPPED\|did not fire\|QC:" /tmp/rg_run.log
  echo "$(date +%T) run $i: $(grep -ho 'CAUGHT\|DROPPED\|did not fire\|ABORTED' /tmp/rg_run.log | head -1)" >> ~/rg_loop_${G}.txt
  sleep 3
done
echo; echo "Summary:"; cat ~/rg_loop_${G}.txt
