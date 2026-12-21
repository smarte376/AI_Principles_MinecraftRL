#!/bin/bash
# Stage 9b: continues the recurrent run rec3_long after stage 9 has finished and been evaluated.
# 5 to 6 rooms, sand monster only (exactly 1 per room), 900-step limit, 400k more steps (1.2M -> 1.6M).
# Results go to logs/eval_9b_*.log; logs/stage9b_DONE.log appears at the very end.
cd "$(dirname "$0")"
source ~/venv311/bin/activate
mkdir -p logs
while [ ! -f logs/stage9_DONE.log ]; do sleep 60; done

ev () {   # ev <checkpoint> <tag> <rooms> <monsters_min> <monsters_max> <type> <max_steps>
  python eval_craftium_maps.py --checkpoint "$1" --n-rooms "$3" --seeds 10 --eps-per-seed 2 \
    --monsters-min "$4" --monsters-max "$5" --monster-types "$6" --max-steps "$7" > "logs/eval_$2.log" 2>&1
}

cp checkpoints/rec3_long/final.zip checkpoints/rec3_long/at1200k.zip
rm -rf luanti-run-*
EXTRA="--gen-rooms 5-6 --monsters-min 1 --monsters-max 2 --monster-types a --kill-reward 0 --lr 5e-5 --ent-coef 0.003 --target-kl 0.02 --rebuild-every 25" \
bash run_chunks_rec.sh checkpoints/rec2_3-4r/final.zip 1600000 rec3_long 2800 900

rm -rf luanti-run-*
M=checkpoints/rec3_long/final.zip
ev $M 9b_5r_a990 5 1 2 a 990
ev $M 9b_6r_a990 6 1 2 a 990
ev $M 9b_4r_a800 4 1 2 a 800
ev $M 9b_4r_default 4 0 5 default 800
echo done > logs/stage9b_DONE.log