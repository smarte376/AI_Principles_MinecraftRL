#!/bin/bash
# Stage 8 (labeled shaped-reward experiment): plain PPO from the stage 7b model with Craftium's own
# kill reward (0.5 per monster killed) on top of the +10 diamond reward. 3 to 4 rooms, flags 1 to 3
# (really 1 to 2 monsters per room), default monster mix, 400k steps.
# Waits for eval_7b.sh to finish first.
cd "$(dirname "$0")"
while pgrep -f "[e]val_7b.sh" > /dev/null; do sleep 30; done
rm -rf luanti-run-*
EXTRA="--gen-rooms 3-4 --monsters-min 1 --monsters-max 3 --monster-types default --kill-reward 0.5 --lr 5e-5 --target-kl 0.02 --ent-coef 0.003 --rebuild-every 25" \
bash run_chunks_v2.sh checkpoints/stage7b_all_types/final.zip 6600000 5 7 stage8_kill05 1900 4 900