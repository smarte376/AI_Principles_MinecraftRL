#!/bin/bash
# usage: bash run_chunks_rec.sh <plain_ppo_start.zip> <total_steps> <run_name> [seed_base] [max_steps]
cd "$(dirname "$0")"
source ~/venv311/bin/activate
INIT="$1"; TOTAL="$2"; NAME="$3"; SEED_BASE="${4:-2100}"; MAXSTEPS="${5:-800}"
EXTRA="${EXTRA:-}"
CHUNK=40000
if [ -z "$NAME" ]; then
  echo "usage: bash run_chunks_rec.sh <plain_ppo_start.zip> <total_steps> <run_name> [seed_base] [max_steps]"
  exit 1
fi
i=0
while true; do
  i=$((i+1))
  if [ -f "checkpoints/$NAME/final.zip" ]; then
    START="--resume checkpoints/$NAME/final.zip"
  else
    START="--init-from $INIT --freeze-cnn"
  fi
  echo "=== chunk $i ($START) ($(date +%H:%M:%S)) ==="
  python train_recurrent.py --n-envs 4 --obs 128 --total "$TOTAL" --chunk "$CHUNK" \
      --seed $((SEED_BASE + 10 * i)) --name "$NAME" --max-steps "$MAXSTEPS" $START $EXTRA
  rc=$?
  if [ "$rc" -eq 3 ]; then echo "reached $TOTAL steps, done"; break; fi
  if [ "$rc" -ne 0 ]; then echo "train_recurrent exited with code $rc, stopping"; break; fi
  sleep 5
done
