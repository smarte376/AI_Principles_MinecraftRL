#!/bin/bash
# Chunked training with the distance range and run name as arguments.
# Restarts the program every CHUNK steps so the game processes' memory leak
# never fills RAM.  Each chunk starts from the previous chunk's saved model,
# with new seeds (new diamond positions).
#
# usage:  bash run_chunks_v2.sh <start_checkpoint.zip> <total_steps> <dmin> <dmax> <run_name> [seed_base] [rooms] [max_steps]
#   e.g.  bash run_chunks_v2.sh checkpoints/stage2_d3-5c/final.zip 800000 5 7 stage3_d5-7
#
# --total is the overall step count (the start checkpoint already has 400000),
# so 800000 here means 400k more steps.
# The latest model is always saved as checkpoints/<run_name>/final.zip
cd "$(dirname "$0")"
source ~/venv311/bin/activate

PREV="$1"
TOTAL="$2"
DMIN="$3"
DMAX="$4"
NAME="$5"
SEED_BASE="${6:-700}"
ROOMS="${7:-1}"
MAXSTEPS="${8:-300}"
EXTRA="${EXTRA:-}"          # e.g. EXTRA="--corridor 2 --spokes 1" for the hub map
CHUNK=40000
i=0

if [ -z "$NAME" ]; then
  echo "usage: bash run_chunks_v2.sh <start_checkpoint.zip> <total_steps> <dmin> <dmax> <run_name> [seed_base] [rooms] [max_steps]"
  exit 1
fi

while true; do
  i=$((i+1))
  echo "=== chunk $i, starting from $PREV ($(date +%H:%M:%S)) ==="
  python train_baseline.py --n-envs 4 --obs 128 --dmin "$DMIN" --dmax "$DMAX" --ent-coef 0.03 \
      --total "$TOTAL" --chunk "$CHUNK" --seed $((SEED_BASE + 10 * i)) \
      --name "$NAME" --resume "$PREV" --rooms "$ROOMS" --max-steps "$MAXSTEPS" $EXTRA
  rc=$?
  if [ "$rc" -eq 3 ]; then echo "reached $TOTAL steps, done"; break; fi
  if [ "$rc" -ne 0 ]; then echo "train_baseline exited with code $rc, stopping"; break; fi
  PREV="checkpoints/$NAME/final.zip"
  sleep 5
done
