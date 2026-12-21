#!/bin/bash
# Waits for stage 7a to finish, evaluates the 7a model (results in logs/), then, if 7a did not
# collapse, runs stage 7b: plain PPO from the 7a model, 3 to 4 rooms, exactly 1 monster per room,
# all four monster types equally likely, no kill reward, 400k steps.
cd "$(dirname "$0")"
source ~/venv311/bin/activate
mkdir -p logs
while pgrep -f "[q]ueue_stage7a" > /dev/null; do sleep 60; done
rm -rf luanti-run-*
M=checkpoints/stage7a_hard_monsters/final.zip
if [ -f "$M" ]; then
  for t in c a b d; do
    python eval_craftium_maps.py --checkpoint $M --n-rooms 4 --seeds 10 --eps-per-seed 2 \
      --monsters-min 1 --monsters-max 2 --monster-types $t > logs/eval_7a_type_$t.log 2>&1
  done
  python eval_craftium_maps.py --checkpoint $M --n-rooms 4 --seeds 10 --eps-per-seed 2 \
    --monsters-min 0 --monsters-max 5 --monster-types default > logs/eval_7a_4r_default.log 2>&1
  python eval_craftium_maps.py --checkpoint $M --n-rooms 3 --seeds 10 --eps-per-seed 2 \
    --monsters-min 1 --monsters-max 4 --monster-types default > logs/eval_7a_3r_m1-3.log 2>&1
fi
if ls checkpoints/stage7a_hard_monsters/COLLAPSED_* > /dev/null 2>&1 || [ ! -f "$M" ]; then
  echo "7a collapsed or has no model: not starting 7b" > logs/queue_after7a_note.log
  exit 0
fi
rm -rf luanti-run-*
EXTRA="--gen-rooms 3-4 --monsters-min 1 --monsters-max 2 --monster-types abcd --kill-reward 0 --lr 5e-5 --target-kl 0.02 --ent-coef 0.003 --rebuild-every 25" \
bash run_chunks_v2.sh $M 6200000 5 7 stage7b_all_types 1700 4 900