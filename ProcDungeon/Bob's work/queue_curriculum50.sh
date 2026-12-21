#!/bin/bash
# Waits for the first curriculum eval (rec2 + 6c2, 4 stages x 20 maps) to finish, then runs the
# partner's FINAL stage (8 rooms, 0-1 monsters per room, cap 3, 2800 steps) on 50 held-out maps
# (seeds 900000000-900000049, the same maps as the partner's own 50-map test) for five models.
#
# Run it as a file, from anywhere:   nohup bash queue_curriculum50.sh > /dev/null 2>&1 &
# Results: logs/c50_<tag>.log   (look at the RESULT line);  logs/curriculum50_DONE.log when finished.
cd "$(dirname "$0")" || exit 1
mkdir -p logs

while [ ! -f logs/curr_DONE.log ]; do sleep 60; done

run() {   # run <tag> <checkpoint> [extra args]
  tag=$1; ckpt=$2; shift 2
  if [ ! -f "$ckpt" ]; then echo "missing $ckpt" > "logs/c50_${tag}.log"; return; fi
  python curriculum_eval.py --checkpoint "$ckpt" --stages s4_8rooms_final --seeds 50 "$@" \
      > "logs/c50_${tag}.log" 2>&1
}

run rec2          checkpoints/rec2_3-4r/final.zip
run 6c2           checkpoints/stage6c2_3-4r_m1-3/final.zip
run rec2_nomem    checkpoints/rec2_3-4r/final.zip --reset-lstm
run stage9        checkpoints/rec3_long/at1200k.zip
run 9c            checkpoints/rec4_5r/final.zip

echo done > logs/curriculum50_DONE.log