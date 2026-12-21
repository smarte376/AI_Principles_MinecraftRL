import argparse
import glob
import os
import shutil
from pathlib import Path
import numpy as np
import gymnasium as gym
import craftium
import imageio.v2 as imageio
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from train import FiveActions

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="./run-logs/rppo-speleo-v3/final_model.zip")
    p.add_argument("--vecnorm", default="./run-logs/rppo-speleo-v3/vecnormalize.pkl")
    p.add_argument("--env-dir", default="./envs/random_speleo")
    p.add_argument("--frameskip", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=2500)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--upscale", type=int, default=6, help="Nearest-neighbor scale factor for video clarity")
    p.add_argument("--out", default="speleo_v3_pov.mp4")
    p.add_argument("--deterministic", action="store_true", help="Use deterministic actions (default: stochastic)")
    return p.parse_args()

def main():
    args = parse_args()
    abs_env_dir = str(Path(args.env_dir).resolve())

    def make_env():
        env = gym.make(
            "Craftium/Speleo-v0",
            max_episode_steps=args.max_steps,
            env_dir=abs_env_dir,
            frameskip=args.frameskip,
            rgb_observations=True,
        )
        env.unwrapped.max_timesteps = args.max_steps
        env = FiveActions(env)
        return env

    venv = DummyVecEnv([make_env])

    if os.path.exists(args.vecnorm):
        print(f"Loading VecNormalize stats: {args.vecnorm}")
        venv = VecNormalize.load(args.vecnorm, venv)
        venv.training = False
        venv.norm_reward = False

    print(f"Loading model: {args.model}")
    model = RecurrentPPO.load(args.model, env=venv, device="cuda")

    obs = venv.reset()
    lstm_states = None
    episode_starts = np.ones((venv.num_envs,), dtype=bool)
    frames = []
    min_y = 5.5

    for step in range(args.max_steps):
        raw_obs = venv.get_original_obs()[0] if hasattr(venv, "get_original_obs") else obs[0]
        if raw_obs.ndim == 3 and raw_obs.shape[0] in (1, 3, 4):
            frame = np.transpose(raw_obs[:3], (1, 2, 0))
        else:
            frame = raw_obs
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        if args.upscale > 1:
            frame = np.repeat(np.repeat(frame, args.upscale, axis=0), args.upscale, axis=1)
        frames.append(frame)

        action, lstm_states = model.predict(
            obs, state=lstm_states, episode_start=episode_starts, deterministic=args.deterministic
        )
        obs, rewards, dones, infos = venv.step(action)
        episode_starts = dones

        # Track actual Y height if exposed in info or from cumulative reward (-player_pos.y)
        info = infos[0]
        if "player_pos" in info:
            min_y = min(min_y, float(info["player_pos"][1]))
        elif "y" in info:
            min_y = min(min_y, float(info["y"]))
        else:
            raw_rew = venv.get_original_reward()[0] if hasattr(venv, "get_original_reward") else rewards[0]
            min_y = min(min_y, float(-raw_rew))

        if dones[0]:
            print(f"Episode finished at step {step + 1} | Lowest Y reached: {min_y:.2f}")
            break

    venv.close()

    for d in glob.glob("luanti-run-*"):
        if os.path.isdir(d):
            shutil.rmtree(d, ignore_errors=True)

    imageio.mimsave(args.out, frames, fps=args.fps)
    print(f"Saved {len(frames)} frames ({len(frames)/args.fps:.1f}s) to {args.out} | Lowest Y: {min_y:.2f}")

if __name__ == "__main__":
    main()
