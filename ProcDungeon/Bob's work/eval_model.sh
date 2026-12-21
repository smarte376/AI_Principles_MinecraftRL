#!/bin/bash
# Usage: bash eval_model.sh <checkpoint.zip> <tag>
# Runs the six standard held-out evaluations (kill reward 0, 800-step limit); results go to logs/eval_<tag>_*.log.
cd "$(dirname "$0")"
source ~/venv311/bin/activate
mkdir -p logs
M="$1"; TAG="$2"
[ -z "$TAG" ] && { echo "usage: bash eval_model.sh <checkpoint.zip> <tag>"; exit 1; }
rm -rf luanti-run-*
for t in c a b d; do
  python eval_craftium_maps.py --checkpoint "$M" --n-rooms 4 --seeds 10 --eps-per-seed 2 \
    --monsters-min 1 --monsters-max 2 --monster-types $t > logs/eval_${TAG}_type_$t.log 2>&1
done
python eval_craftium_maps.py --checkpoint "$M" --n-rooms 4 --seeds 10 --eps-per-seed 2 \
  --monsters-min 0 --monsters-max 5 --monster-types default > logs/eval_${TAG}_4r_default.log 2>&1
python eval_craftium_maps.py --checkpoint "$M" --n-rooms 3 --seeds 10 --eps-per-seed 2 \
  --monsters-min 1 --monsters-max 4 --monster-types default > logs/eval_${TAG}_3r_m1-3.log 2>&1
echo done > logs/eval_${TAG}_DONE.log