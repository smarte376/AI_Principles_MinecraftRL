#!/bin/bash
# Stage 9c: a gentler second attempt at the memory test on bigger dungeons.
# Starts from the stage 9 model (checkpoints/rec3_long/at1200k.zip, 1.2M steps) in a NEW run, rec4_5r,
# so the damaged rec3_long/final.zip is not touched.
# 5 rooms only, sand monster (exactly 1 per room), 900-step limit, entropy bonus lowered to 0.001,
# lr 5e-5, 240k steps (1.2M -> 1.44M).  Then evaluates on 5 and 6 rooms (990 steps), 4 rooms and 4 rooms default.
# Results: logs/eval_9c_*.log; logs/stage9c_DONE.log at the end.
cd "$(dirname "$0")"
source ~/venv311/bin/activate
mkdir -p logs checkpoints/rec4_5r

ev () {   # ev <checkpoint> <tag> <rooms> <monsters_min> <monsters_max> <type> <max_steps>
  python eval_craftium_maps.py --checkpoint "$1" --n-rooms "$3" --seeds 10 --eps-per-seed 2 \
    --monsters-min "$4" --monsters-max "$5" --monster-types "$6" --max-steps "$7" > "logs/eval_$2.log" 2>&1
}

if [ ! -f checkpoints/rec4_5r/final.zip ]; then cp checkpoints/rec3_long/at1200k.zip checkpoints/rec4_5r/final.zip; fi
rm -rf luanti-run-*
EXTRA="--gen-rooms 5 --monsters-min 1 --monsters-max 2 --monster-types a --kill-reward 0 --lr 5e-5 --ent-coef 0.001 --target-kl 0.02 --rebuild-every 25" \
bash run_chunks_rec.sh checkpoints/rec2_3-4r/final.zip 1440000 rec4_5r 3000 900

rm -rf luanti-run-*
M=checkpoints/rec4_5r/final.zip
ev $M 9c_5r_a990 5 1 2 a 990
ev $M 9c_6r_a990 6 1 2 a 990
ev $M 9c_4r_a800 4 1 2 a 800
ev $M 9c_4r_default 4 0 5 default 800
echo done > logs/stage9c_DONE.log