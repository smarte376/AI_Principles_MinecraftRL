"""
Record videos of a trained v17 agent on unseen maps.

Modes:
  --mode first-success   keep playing until one episode collects the diamond, save it, stop (default)
  --mode successes       save the first --num-videos winning episodes
  --mode timeouts        save the first --num-videos episodes that ran out of time
  --mode all             save the first --num-videos episodes, win or lose

"""
import json
import os
import sys
import time

import numpy as np
import torch
import imageio.v2 as imageio
from stable_baselines3 import PPO

import Proc_Dungeon_train_v17 as v17
from dungeon_levels import EVAL_STAGES, HELDOUT_SEED_BASE


def _ckpt_from_argv():
    for i, a in enumerate(sys.argv):
        if a == "--ckpt" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith("--ckpt="):
            return a.split("=", 1)[1]
    return None


def parse_args(v15):
    p = v15.build_parser()
    p.add_argument("--ckpt", required=True, help="Checkpoint .zip to record")
    p.add_argument("--out-dir", default="./videos")
    p.add_argument("--mode", choices=["first-success", "successes", "timeouts", "all"], default="first-success")
    p.add_argument("--num-videos", type=int, default=3, help="Videos to save in 'successes' / 'timeouts' / 'all' mode")
    p.add_argument("--max-episodes", type=int, default=200, help="Give up after this many episodes")
    p.add_argument("--seed-offset", type=int, default=0,
                   help="Start at held-out map number N (use a different value to get different maps)")
    p.add_argument("--maps", type=str, default="",
                   help="Comma-separated held-out map numbers to play (cycled), e.g. 21,29,28. Default: 0,1,2,...")
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--scale", type=int, default=6, help="Upscale factor for the 64x64 agent view")
    p.set_defaults(num_envs=1)
    return p.parse_args()


def new_track():
    return dict(x=[], y=[], z=[], yaw=[], pitch=[], action=[], reward=[])


def add_track(t, info, action, reward):
    pos = info.get("player_pos")
    for k, j in (("x", 0), ("y", 1), ("z", 2)):
        t[k].append(float(pos[j]) if pos is not None else np.nan)
    t["yaw"].append(float(info.get("player_yaw", np.nan)))
    t["pitch"].append(float(info.get("pitch_deg", np.nan)))
    t["action"].append(int(action))
    t["reward"].append(float(reward))


def upscale(frame, scale):
    return np.repeat(np.repeat(frame, scale, axis=0), scale, axis=1)


def main():
    ckpt = _ckpt_from_argv()
    v15 = v17.module_for_checkpoint(ckpt) if ckpt else v17
    args = parse_args(v15)
    stages = EVAL_STAGES
    stage_name = stages[args.eval_stage][0]
    os.makedirs(args.out_dir, exist_ok=True)
    v15.cleanup_luanti(startup=True)
    v15._install_exit_cleanup()

    # Held-out seeds (never used in training), dealt round-robin to the envs. Each env gets enough
    # that it never runs out (and falls back to a random, possibly-seen map) before the others finish.
    if args.maps:
        chosen = [int(m) for m in args.maps.split(",") if m.strip()]
        seeds = [HELDOUT_SEED_BASE + chosen[i % len(chosen)] for i in range(args.max_episodes * args.num_envs)]
    else:
        seeds = [HELDOUT_SEED_BASE + args.seed_offset + i
                 for i in range(args.max_episodes * args.num_envs)]
    per_env = [[(args.eval_stage, s) for s in seeds[i::args.num_envs]] for i in range(args.num_envs)]
    envs = v15.build_vec_env(args, stages, eval_levels_per_env=per_env)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"** Loading {args.ckpt} on {device}; stage {stage_name}, mode {args.mode}, "
          f"deterministic={args.eval_deterministic}")
    model = PPO.load(args.ckpt, env=envs, device=device)

    start_time = int(time.time())
    target = 1 if args.mode == "first-success" else args.num_videos
    saved, summary = 0, []
    finished = 0
    obs = envs.reset()
    frames = [[obs["image"][i].copy()] for i in range(envs.num_envs)]
    tracks = [new_track() for _ in range(envs.num_envs)]
    try:
        while saved < target and finished < args.max_episodes:
            actions, _ = model.predict(obs, deterministic=args.eval_deterministic)
            obs, rewards, dones, infos = envs.step(actions)
            for i, (done, info) in enumerate(zip(dones, infos)):
                add_track(tracks[i], info, actions[i], rewards[i])
                if not done:
                    frames[i].append(obs["image"][i].copy())
                    continue
                term = info.get("terminal_observation")
                if term is not None:
                    frames[i].append(term["image"].copy())
                s = info.get("episode_stats", {})
                finished += 1
                win = bool(s.get("success", 0))
                map_no = s.get("seed", 0) - HELDOUT_SEED_BASE
                outcome = ("SUCCESS" if win else "died" if s.get("died")
                           else "crashed" if s.get("crashed") else "timeout")
                print(f"[ep {finished:03d}] map {map_no:4d} {outcome:7s} steps={s.get('steps')} "
                      f"kills={s.get('kills')} monsters={s.get('monsters')} "
                      f"maze_dist={s.get('start_dist')}", flush=True)
                if outcome == "crashed":  # Luanti stopped responding: not the agent's doing
                    frames[i] = [obs["image"][i].copy()]
                    tracks[i] = new_track()
                    continue
                keep = (args.mode == "all" or (args.mode == "timeouts" and outcome == "timeout")
                        or (args.mode in ("first-success", "successes") and win))
                if keep and saved < target:
                    path = os.path.join(args.out_dir,
                                        f"v17_{stage_name}_map{map_no}_{outcome.lower()}_{int(time.time())}.mp4")
                    with imageio.get_writer(path, fps=args.fps, macro_block_size=1) as w:
                        for fr in frames[i]:
                            w.append_data(upscale(fr, args.scale))
                    np.savez_compressed(path[:-4] + ".track.npz",
                                        **{k: np.asarray(v, dtype=np.float32) for k, v in tracks[i].items()})
                    saved += 1
                    entry = {k: (v.item() if hasattr(v, "item") else v) for k, v in s.items()}
                    entry.update(video=path, map=map_no, eval_stage=args.eval_stage, stage_name=stage_name,
                                 max_monsters=args.max_monsters, fps=args.fps)
                    summary.append(entry)
                    # write the summary after every video, so a crash later doesn't lose it
                    with open(os.path.join(args.out_dir, f"record_summary_{start_time}.json"), "w") as f:
                        json.dump(summary, f, indent=1)
                    print(f"** Saved {path} ({saved}/{target})", flush=True)
                frames[i] = [obs["image"][i].copy()]
                tracks[i] = new_track()
    finally:
        envs.close()
        v15.cleanup_luanti()

    if saved < target:
        print(f"** Only saved {saved}/{target} videos after {finished} episodes")


if __name__ == "__main__":
    main()
