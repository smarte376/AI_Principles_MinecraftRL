#!/bin/bash
# Trains in chunks and restarts the whole program between chunks, so the game
# processes' memory leak (about 0.8 GB per minute with 4 workers at 128x128)
# never gets a chance to fill RAM.  Each chunk starts from the previous chunk's
# saved model, with fresh diamond positions (new seed).
#
# usage:  bash run_chunks.sh <starting_checkpoint.zip> [total_steps]
#   e.g.  bash run_chunks.sh checkpoints/stage2_d3-5/ppo_149998_steps.zip 400000
#
# The model after each chunk is saved as checkpoints/stage2_d3-5c/final.zip
cd "$(dirname "$0")"
source ~/venv311/bin/activate

PREV="$1"
TOTAL="${2:-400000}"
NAME=stage2_d3-5c
CHUNK=40000
i=0

while true; do
  i=$((i+1))
  echo "=== chunk $i, starting from $PREV ($(date +%H:%M:%S)) ==="
  python train_baseline.py --n-envs 4 --obs 128 --dmin 3 --dmax 5 --ent-coef 0.03 \
      --total "$TOTAL" --chunk "$CHUNK" --seed $((500 + 10 * i)) \
      --name "$NAME" --resume "$PREV"
  rc=$?
  if [ "$rc" -eq 3 ]; then echo "reached $TOTAL steps, done"; break; fi
  if [ "$rc" -ne 0 ]; then echo "train_baseline exited with code $rc, stopping"; break; fi
  PREV="checkpoints/$NAME/final.zip"
  sleep 5
done