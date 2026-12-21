#!/bin/bash
# Stage 9: the memory test on bigger dungeons.
#  1. Baseline evaluations on 5- and 6-room dungeons (sand monster, exactly 1 per room, 990-step limit)
#     for the plain 6c2 model and for the recurrent rec2_3-4r model.
#  2. Recurrent PPO from rec2_3-4r: 4 to 5 rooms, sand monster only (flags 1 to 2 = exactly 1 per room),
#     900-step limit, entropy 0.003, lr 5e-5, 400k more steps (run rec3_long, 800,768 -> 1,200,000).
#  3. Evaluation of rec3_long on 4 rooms (sand, 800 steps), 5 and 6 rooms (sand, 990 steps) and 4 rooms (default monsters).
# Results go to logs/eval_*.log.  logs/stage9_DONE.log appears at the very end.
cd "$(dirname "$0")"
source ~/venv311/bin/activate
mkdir -p logs

ev () {   # ev <checkpoint> <tag> <rooms> <monsters_min> <monsters_max> <type> <max_steps>
  python eval_craftium_maps.py --checkpoint "$1" --n-rooms "$3" --seeds 10 --eps-per-seed 2 \
    --monsters-min "$4" --monsters-max "$5" --monster-types "$6" --max-steps "$7" > "logs/eval_$2.log" 2>&1
}

rm -rf luanti-run-*
ev checkpoints/stage6c2_3-4r_m1-3/final.zip b6c2_5r_a990 5 1 2 a 990
ev checkpoints/stage6c2_3-4r_m1-3/final.zip b6c2_6r_a990 6 1 2 a 990
ev checkpoints/rec2_3-4r/final.zip brec2_5r_a990 5 1 2 a 990
ev checkpoints/rec2_3-4r/final.zip brec2_6r_a990 6 1 2 a 990

mkdir -p checkpoints/rec3_long
if [ ! -f checkpoints/rec3_long/final.zip ]; then cp checkpoints/rec2_3-4r/final.zip checkpoints/rec3_long/final.zip; fi
rm -rf luanti-run-*
EXTRA="--gen-rooms 4-5 --monsters-min 1 --monsters-max 2 --monster-types a --kill-reward 0 --lr 5e-5 --ent-coef 0.003 --target-kl 0.02 --rebuild-every 25" \
bash run_chunks_rec.sh checkpoints/rec2_3-4r/final.zip 1200000 rec3_long 2600 900

rm -rf luanti-run-*
M=checkpoints/rec3_long/final.zip
ev $M 9_4r_a800 4 1 2 a 800
ev $M 9_5r_a990 5 1 2 a 990
ev $M 9_6r_a990 6 1 2 a 990
ev $M 9_4r_default 4 0 5 default 800
echo done > logs/stage9_DONE.log