"""
Record demonstrations from a trained plain PPO agent (the "teacher") for imitation learning.

Each episode is saved as demos/<name>/ep_00000.npz with
    frames  (T, 128, 128, 3) uint8   the newest frame at each decision (the 4-frame stack is rebuilt later)
    probs   (T, 6) float32           the teacher's action probabilities at each step
    won     bool                     the episode ended with the diamond
    final_reward  float              reward of the last step (10 for a win, else 0)
The teacher plays with its normal random action choice (same as in our evaluations), on training
dungeons only (seeds below 400000, never the held-out 500000+ ones).

  python collect_demos.py --teacher checkpoints/stage6b2_3r_m1-4/final.zip --out demos/teacher6b2 \
      --episodes 300 --gen-rooms 3-4 --monsters-min 1 --monsters-max 3 --monster-types default

It can be stopped and started again: it counts the episodes already saved and carries on.
About 300 episodes is 50k to 70k steps and roughly 3 GB of disk.
"""
import argparse
import glob
import os

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack

from train_baseline import make_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, help="plain PPO .zip")
    ap.add_argument("--out", required=True, help="folder for the episode files")
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=3000, help="dungeon seed base (keep below 400000)")
    ap.add_argument("--max-steps", type=int, default=900)
    ap.add_argument("--obs", type=int, default=128)
    ap.add_argument("--gen-rooms", default="3-4")
    ap.add_argument("--room-min", type=int, default=7)
    ap.add_argument("--room-max", type=int, default=15)
    ap.add_argument("--monsters-min", type=int, default=1)
    ap.add_argument("--monsters-max", type=int, default=3)
    ap.add_argument("--monster-types", default="default")
    ap.add_argument("--rebuild-every", type=int, default=25)
    a = ap.parse_args()
    assert a.seed < 400_000, "demo dungeons must never be held-out dungeons (500000+)"

    os.makedirs(a.out, exist_ok=True)
    saved = len(glob.glob(os.path.join(a.out, "ep_*.npz")))
    if saved >= a.episodes:
        print(f"already {saved} episodes in {a.out}; nothing to do")
        return
    # a restart must not replay the same dungeons: shift the seeds by the number already saved
    seed = a.seed + 1000 * (saved // 50)

    gen = dict(n_rooms=a.gen_rooms, room_min=a.room_min, room_max=a.room_max,
               monsters_max=a.monsters_max, rebuild_every=a.rebuild_every,
               monsters_min=a.monsters_min, monster_types=a.monster_types, kill_reward=0.0)
    venv = SubprocVecEnv([make_fn(i, seed, 0, 0, a.max_steps, a.obs, 4, 2, 1, None, gen)
                          for i in range(a.n_envs)])
    venv = VecFrameStack(venv, 4)
    teacher = PPO.load(a.teacher, device="auto")
    rng = np.random.default_rng(seed)
    print(f"teacher {a.teacher}; saving to {a.out}; {saved} episodes already there; target {a.episodes}")

    obs = venv.reset()
    bufs = [dict(frames=[], probs=[]) for _ in range(a.n_envs)]
    wins = steps_total = session = 0
    while saved < a.episodes:
        t, _ = teacher.policy.obs_to_tensor(obs)
        with torch.no_grad():
            probs = teacher.policy.get_distribution(t).distribution.probs.cpu().numpy().astype(np.float64)
        probs /= probs.sum(axis=1, keepdims=True)
        actions = np.array([rng.choice(probs.shape[1], p=p) for p in probs])
        for i in range(a.n_envs):
            bufs[i]["frames"].append(obs[i, :, :, -3:].copy())    # newest frame of the stack
            bufs[i]["probs"].append(probs[i].astype(np.float32))
        obs, rewards, dones, infos = venv.step(actions)
        for i in range(a.n_envs):
            if not dones[i]:
                continue
            won = bool(infos[i].get("is_success", False))
            b = bufs[i]
            if saved < a.episodes:
                np.savez(os.path.join(a.out, f"ep_{saved:05d}.npz"),
                         frames=np.stack(b["frames"]).astype(np.uint8),
                         probs=np.stack(b["probs"]),
                         won=np.array(won), final_reward=np.array(float(rewards[i]), dtype=np.float32))
                saved += 1
                wins += won
                session += 1
                steps_total += len(b["frames"])
                if saved % 10 == 0:
                    print(f"{saved}/{a.episodes} episodes, {steps_total} steps, {wins}/{session} wins this session",
                          flush=True)
            bufs[i] = dict(frames=[], probs=[])
    venv.close()
    print(f"done: {saved} episodes in {a.out}")


if __name__ == "__main__":
    main()