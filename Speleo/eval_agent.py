import argparse
import glob
import os
import shutil
from pathlib import Path
import numpy as np
import gymnasium as gym
import craftium
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from train import FiveActions

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="./run-logs/rppo-speleo-v6/final_model.zip")
    p.add_argument("--vecnorm", default="./run-logs/rppo-speleo-v6/vecnormalize.pkl")
    p.add_argument("--env-dir", default="./envs/random_speleo")
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--frameskip", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=2500)
    p.add_argument("--success-height", type=float, default=-35.0)
    p.add_argument("--deterministic", action="store_true")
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
        return FiveActions(env)

    venv = DummyVecEnv([make_env])
    if os.path.exists(args.vecnorm):
        venv = VecNormalize.load(args.vecnorm, venv)
        venv.training = False
        venv.norm_reward = False

    model = RecurrentPPO.load(args.model, env=venv, device="cuda")

    min_heights, ep_lengths, ep_rewards = [], [], []
    mode = "deterministic" if args.deterministic else "stochastic"
    print(f"Evaluating {args.episodes} unseen caves ({mode})...")

    for ep in range(args.episodes):
        obs = venv.reset()
        lstm_states = None
        episode_starts = np.ones((1,), dtype=bool)
        cur_y = 5.5
        min_y = cur_y
        tot_rew = 0.0

        for step in range(args.max_steps):
            action, lstm_states = model.predict(
                obs, state=lstm_states, episode_start=episode_starts, deterministic=args.deterministic
            )
            obs, rewards, dones, infos = venv.step(action)
            episode_starts = dones

            raw_rew = float(venv.get_original_reward()[0]) if hasattr(venv, "get_original_reward") else float(rewards[0])
            tot_rew += raw_rew

            info = infos[0]
            if "player_pos" in info:
                cur_y = float(info["player_pos"][1])
            elif "y" in info:
                cur_y = float(info["y"])
            else:
                # Reconstruct approximate height if DeltaDepthWrapper is active (ignoring step penalty)
                cur_y = -raw_rew if raw_rew > 1.0 else cur_y
            min_y = min(min_y, cur_y)

            if dones[0]:
                min_heights.append(min_y)
                ep_lengths.append(step + 1)
                ep_rewards.append(tot_rew)
                print(f"Ep {ep+1:02d}/{args.episodes} | min_y={min_y:6.2f} | steps={step+1:4d} | reward={tot_rew:6.1f}")
                break

    venv.close()
    for d in glob.glob("luanti-run-*"):
        if os.path.isdir(d):
            shutil.rmtree(d, ignore_errors=True)

    min_heights = np.array(min_heights)
    ep_lengths = np.array(ep_lengths)
    ep_rewards = np.array(ep_rewards)
    success_rate = np.mean(min_heights < args.success_height) * 100.0
    goal_rate = np.mean(min_heights <= -44.0) * 100.0

    print("\n--- Validation Summary ---")
    print(f"Mode:                {mode}")
    print(f"Episodes:            {args.episodes}")
    print(f"Success (< {args.success_height}):   {success_rate:.1f}%")
    print(f"Full Floor (<= -44): {goal_rate:.1f}%")
    print(f"Min Height Mean±SD:  {min_heights.mean():.2f} ± {min_heights.std():.2f}")
    print(f"Episode Len Mean±SD: {ep_lengths.mean():.1f} ± {ep_lengths.std():.1f}")
    print(f"Reward Mean±SD:      {ep_rewards.mean():.1f} ± {ep_rewards.std():.1f}")

if __name__ == "__main__":
    main()
