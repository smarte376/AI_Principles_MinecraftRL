import os
from argparse import ArgumentParser
from collections import deque
from pathlib import Path

import numpy as np
import gymnasium as gym
import craftium
from sb3_contrib import RecurrentPPO
from stable_baselines3.common import logger
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import (
    SubprocVecEnv, VecEnvWrapper, VecMonitor, VecNormalize
)


def parse_args():
    p = ArgumentParser()
    p.add_argument("--env-dir", default="./envs/random_speleo")
    p.add_argument("--run-name", default="recurrent-ppo-random-caves")
    p.add_argument("--runs-dir", default="./run-logs/")
    p.add_argument("--total-timesteps", type=int, default=5_000_000)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--frameskip", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--checkpoint-every", type=int, default=50_000)
    p.add_argument("--success-height", type=float, default=-35.0,
                   help="Episode counts as success if min Y reaches below this")
    p.add_argument("--window", type=int, default=32)
    return p.parse_args()


class FiveActions(gym.ActionWrapper):
    """Restricts actions to: 0=no-op, 1=forward, 2=jump, 3=look_right, 4=look_left."""
    def __init__(self, env):
        super().__init__(env)
        self.action_space = gym.spaces.Discrete(5)

    def action(self, a):
        return a


class DeltaDepthWrapper(gym.RewardWrapper):
    """Rewards reaching new personal-best depth in the current random cave
    instead of letting the agent camp inside a shallow pit."""
    def __init__(self, env, step_penalty=-0.02):
        super().__init__(env)
        self.step_penalty = step_penalty
        self.best_depth = 0.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.best_depth = 0.0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        current_y = -float(reward)  # Lua sends set_reward(-pos.y)
        info["raw_height"] = current_y

        depth = -current_y
        progress = max(0.0, depth - self.best_depth)
        if progress > 0.0:
            self.best_depth = depth

        shaped_reward = (progress * 5.0) + self.step_penalty
        return obs, shaped_reward, terminated, truncated, info


class HeightTracker(VecEnvWrapper):
    def __init__(self, venv):
        super().__init__(venv)
        self.cur_min = np.full(venv.num_envs, np.inf)

    def reset(self):
        self.cur_min[:] = np.inf
        return self.venv.reset()

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        for i, info in enumerate(infos):
            h = info.get("raw_height", -rewards[i])
            self.cur_min[i] = min(self.cur_min[i], h)
            if dones[i]:
                info["min_height"] = float(self.cur_min[i])
                self.cur_min[i] = np.inf
        return obs, rewards, dones, infos


class SuccessCallback(BaseCallback):
    def __init__(self, threshold, window, csv_path):
        super().__init__()
        self.threshold = threshold
        self.mins = deque(maxlen=window)
        self.csv_path = csv_path
        self.f = None

    def _on_training_start(self):
        self.f = open(self.csv_path, "w")
        self.f.write("timestep,min_height\n")

    def _on_step(self):
        for info in self.locals["infos"]:
            if "min_height" in info:
                self.mins.append(info["min_height"])
                self.f.write(f"{self.num_timesteps},{info['min_height']}\n")
        return True

    def _on_rollout_end(self):
        if self.mins:
            m = np.array(self.mins)
            self.logger.record("custom/success_rate", float((m < self.threshold).mean()))
            self.logger.record("custom/min_height_mean", float(m.mean()))
        self.f.flush()

    def _on_training_end(self):
        self.f.close()


def make_env(env_dir, frameskip, seed):
    abs_env_dir = str(Path(env_dir).resolve())

    def _init():
        env = gym.make(
            "Craftium/Speleo-v0",
            max_episode_steps=2500,
            env_dir=abs_env_dir,
            frameskip=frameskip,
            rgb_observations=True,
        )
        env.unwrapped.max_timesteps = 2500
        env = FiveActions(env)
        env = DeltaDepthWrapper(env)
        env.reset(seed=seed)
        return env

    return _init


if __name__ == "__main__":
    args = parse_args()

    log_path = os.path.join(args.runs_dir, args.run_name)
    os.makedirs(log_path, exist_ok=True)
    print(f"** Storing run data in {log_path}")
    new_logger = logger.configure(log_path, ["stdout", "csv", "tensorboard"])

    envs = SubprocVecEnv(
        [make_env(args.env_dir, args.frameskip, args.seed + i)
         for i in range(args.num_envs)]
    )
    envs = HeightTracker(envs)
    envs = VecMonitor(envs)
    envs = VecNormalize(envs, norm_obs=False, norm_reward=True)

    model = RecurrentPPO(
        "CnnLstmPolicy",
        envs,
        n_steps=512,
        batch_size=1024,
        n_epochs=4,
        learning_rate=lambda p: max(args.lr * p, 2e-5),
        ent_coef=args.ent_coef,
        policy_kwargs=dict(
            lstm_hidden_size=256,
            n_lstm_layers=1,
            shared_lstm=False,
            enable_critic_lstm=True,
        ),
        seed=args.seed,
        device="cuda",
        tensorboard_log="./runs",
        verbose=1,
    )
    model.set_logger(new_logger)

    callbacks = [
        CheckpointCallback(
            save_freq=max(args.checkpoint_every // args.num_envs, 1),
            save_path=os.path.join(log_path, "checkpoints"),
            name_prefix="rppo",
        ),
        SuccessCallback(
            args.success_height,
            args.window,
            os.path.join(log_path, "episodes.csv"),
        ),
    ]

    model.learn(total_timesteps=args.total_timesteps, tb_log_name=args.run_name, callback=callbacks)
    model.save(os.path.join(log_path, "final_model"))
    envs.save(os.path.join(log_path, "vecnormalize.pkl"))
    envs.close()
