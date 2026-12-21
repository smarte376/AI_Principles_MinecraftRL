#!/bin/bash
# Evaluates the stage 7b model the same way as the 7a model; results go to logs/.
cd "$(dirname "$0")"
source ~/venv311/bin/activate
mkdir -p logs
rm -rf luanti-run-*
M=checkpoints/stage7b_all_types/final.zip
for t in c a b d; do
  python eval_craftium_maps.py --checkpoint $M --n-rooms 4 --seeds 10 --eps-per-seed 2 \
    --monsters-min 1 --monsters-max 2 --monster-types $t > logs/eval_7b_type_$t.log 2>&1
done
python eval_craftium_maps.py --checkpoint $M --n-rooms 4 --seeds 10 --eps-per-seed 2 \
  --monsters-min 0 --monsters-max 5 --monster-types default > logs/eval_7b_4r_default.log 2>&1
python eval_craftium_maps.py --checkpoint $M --n-rooms 3 --seeds 10 --eps-per-seed 2 \
  --monsters-min 1 --monsters-max 4 --monster-types default > logs/eval_7b_3r_m1-3.log 2>&1