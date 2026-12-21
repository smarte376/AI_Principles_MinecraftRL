#!/bin/bash
# Waits for the recurrent run (rec2_3-4r) to finish, then starts stage 7a:
# plain PPO from the 6c2 model, 3 to 4 rooms, exactly 1 monster per room, only the stone monster (c); d, the mese monster, can be added later
# monster type, no kill reward, 400k steps.
cd "$(dirname "$0")"
while pgrep -f "[t]rain_recurrent.py" > /dev/null; do sleep 60; done
rm -rf luanti-run-*
EXTRA="--gen-rooms 3-4 --monsters-min 1 --monsters-max 2 --monster-types c --kill-reward 0 --lr 5e-5 --target-kl 0.02 --ent-coef 0.003 --rebuild-every 25" \
bash run_chunks_v2.sh checkpoints/stage6c2_3-4r_m1-3/final.zip 5800000 5 7 stage7a_hard_monsters 1500 4 900