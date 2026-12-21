"""
Run one of OUR models (plain PPO or recurrent, pixels only) on the levels from the project
partner's curriculum (dungeon_levels.py, v15), and report wins / deaths / timeouts per level.

Needs dungeon_levels.py in the same folder (the partner's file, unchanged).

What is the same as the partner's test:
  - the maps: dungeon_levels.generate_map(seed, stage mapgen kwargs), same stage definitions
    (room counts and sizes, dispersion 0.4, 0/1 sand monsters per room), final stage capped at
    3 monsters per map
  - the step limits per stage (1000 / 600 / 1200 / 2000 / 2800 agent steps), frameskip 4
  - held-out seeds from 900,000,000 up (never used for our training either)
  - success = collecting the diamond

What is different (it is OUR agent, not theirs):
  - raw 128x128 RGB, 4 stacked frames, our 6 actions; no wall grid, no heading, no distance reward
  - kill reward 0 (as in all our other evals)

Usage:
  python curriculum_eval.py --checkpoint checkpoints/rec2_3-4r/final.zip
  python curriculum_eval.py --checkpoint ... --stages s3_5rooms_0-1a,s4_8rooms_final --seeds 10
  python curriculum_eval.py --checkpoint ... --reset-lstm      # memory test (recurrent models only)
  python curriculum_eval.py --checkpoint ... --stages s4_8rooms_final --maps 25,39,17,43,44,48 --eps-per-seed 3
  python curriculum_eval.py --checkpoint ... --stages s4_8rooms_final --maps 25,39,17,43,44,48 --eps-per-seed 3 --mirror
      # the maps every model failed, with and without the left-right mirror; each episode prints its
      # turn-right / turn-left share of actions (in the agent's own view)

Stage names: s0_3rooms_nav, s1_arena_combat, s2_3rooms_1a, s3_5rooms_0-1a, s4_8rooms_final.
Time: episodes that time out use the whole step limit (2800 on the last stage), so run the
big stages with few seeds first.  Maps are saved to curriculum_maps/ (player layer).
"""
import argparse
import io
import os
import zipfile

import craftium
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from craftium_env import CraftiumMapEnv
from eval_craftium_maps import MirrorEnv
from dungeon_levels import DEFAULT_STAGES, DungeonLayout, generate_map
from train_baseline import ACTIONS

HELDOUT_SEED_BASE = 900_000_000      # same as the partner's LevelSampler.HELDOUT_SEED_BASE
FINAL_STAGE = "s4_8rooms_final"
FINAL_MAX_MONSTERS = 3               # the partner's target test caps the whole map at 3 monsters
DEFAULT_STAGE_NAMES = "s0_3rooms_nav,s2_3rooms_1a,s3_5rooms_0-1a,s4_8rooms_final"


class PartnerMapEnv(CraftiumMapEnv):
    """CraftiumMapEnv, but the dungeon comes from the partner's generate_map(seed, kwargs)."""

    def __init__(self, seed, mapgen_kwargs, max_monsters, obs=128, frameskip=4, max_agent_steps=1000,
                 map_dir="curriculum_maps", tag="map"):
        gym.Env.__init__(self)
        self.frameskip, self.max_agent_steps, self.obs_size = frameskip, max_agent_steps, obs
        self.mapgen_kwargs, self.max_monsters, self.map_dir, self.tag = mapgen_kwargs, max_monsters, map_dir, tag
        self.base_seed = seed
        self.rebuild_every, self.episodes, self.heldout, self.build_count = 0, 0, True, 0
        self.raw = None
        self._build()
        self.observation_space = gym.spaces.Box(0, 255, (obs, obs, 3), np.uint8)
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self.t = 0

    def _build(self):
        amap = generate_map(self.base_seed, self.mapgen_kwargs, max_monsters=self.max_monsters)
        self.layout = DungeonLayout(amap)
        self.raw = craftium.make_dungeon_env(
            ascii_map=amap, return_map_str=False,
            obs_width=self.obs_size, obs_height=self.obs_size,
            # our wrapper does the frameskip itself (4 raw steps per agent step), so Craftium's own
            # step cap must be 4x the agent-step limit or it ends the episode early (~998 agent steps)
            max_timesteps=int(self.max_agent_steps * self.frameskip + 200),
            minetest_conf=dict(rwd_kill_monster=0.0),
        )
        if self.map_dir:
            os.makedirs(self.map_dir, exist_ok=True)
            layers = amap.split("\n-\n")
            with open(os.path.join(self.map_dir, f"{self.tag}_{self.base_seed}.txt"), "w") as f:
                f.write(layers[1] if len(layers) > 1 else amap)
        self.build_count += 1


def load_model(path):
    with zipfile.ZipFile(path) as z:
        weights = torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu", weights_only=True)
    if any("lstm" in k for k in weights):
        from sb3_contrib import RecurrentPPO
        return RecurrentPPO.load(path), True
    return PPO.load(path), False


def run_stage(model, recurrent, stage, a):
    name, max_steps, kwargs = stage
    max_monsters = FINAL_MAX_MONSTERS if name == FINAL_STAGE else None
    limit = a.max_steps or max_steps
    wins = deaths = timeouts = 0
    lens = []
    print(f"\n=== {name}: {kwargs['n_rooms']} rooms, monsters {kwargs.get('min_monsters_per_room', 0)}-"
          f"{kwargs.get('max_monsters_per_room', 0)} per room (max_per_room exclusive), "
          f"cap {max_monsters}, limit {limit} agent steps ===", flush=True)
    ids = [int(x) for x in a.maps.split(",")] if a.maps else [a.seed0 + s for s in range(a.seeds)]
    for mid in ids:
        seed = HELDOUT_SEED_BASE + mid

        def make():
            env = PartnerMapEnv(seed, kwargs, max_monsters, obs=a.obs, max_agent_steps=limit, tag=name[:2])
            return MirrorEnv(env) if a.mirror else env
        venv = VecFrameStack(DummyVecEnv([make]), 4)
        lay = venv.envs[0].unwrapped.layout
        obs = venv.reset()
        state, start = None, np.ones((1,), dtype=bool)
        for ep in range(a.eps_per_seed):
            steps = 0
            acts = np.zeros(6)       # how often each action was chosen (agent's own view)
            while True:
                if recurrent:
                    if a.reset_lstm:                       # memory test: forget everything each step
                        state, start = None, np.ones((1,), dtype=bool)
                    action, state = model.predict(obs, state=state, episode_start=start, deterministic=False)
                else:
                    action, _ = model.predict(obs, deterministic=False)
                obs, _, dones, infos = venv.step(action)
                start = dones
                steps += 1
                acts[int(action[0])] += 1
                if dones[0]:
                    won = bool(infos[0].get("is_success", False))
                    died = bool(infos[0].get("died", False))
                    break
            wins += won; deaths += died; timeouts += (not won and not died); lens.append(steps)
            outcome = "WIN" if won else ("DIED" if died else "timeout")
            print(f"  map {seed - HELDOUT_SEED_BASE:4d} ep{ep}: {outcome:7s} steps={steps:4d}  "
                  f"monsters={lay.n_monsters}  maze_dist_to_diamond={lay.spawn_dist}  "
                  f"turn right {acts[1] / steps:3.0%} left {acts[2] / steps:3.0%}", flush=True)
        venv.close()
    n = wins + deaths + timeouts
    print(f"RESULT {name}: {wins}/{n} wins ({wins / n:.0%})  deaths {deaths}  timeouts {timeouts}  "
          f"mean steps {np.mean(lens):.0f}", flush=True)
    return name, wins, deaths, timeouts, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--stages", default=DEFAULT_STAGE_NAMES, help="comma-separated stage names")
    ap.add_argument("--seeds", type=int, default=20, help="different maps per stage")
    ap.add_argument("--eps-per-seed", type=int, default=1)
    ap.add_argument("--seed0", type=int, default=0, help="offset added to 900,000,000")
    ap.add_argument("--obs", type=int, default=128)
    ap.add_argument("--max-steps", type=int, default=0, help="override every stage's step limit (0 = partner's)")
    ap.add_argument("--maps", default="", help="comma-separated map numbers to run (e.g. 25,39,17); "
                                               "overrides --seeds/--seed0. Map n = seed 900,000,000 + n")
    ap.add_argument("--mirror", action="store_true",
                    help="play a left-right mirror image of each dungeon (frames flipped, turn actions swapped)")
    ap.add_argument("--reset-lstm", action="store_true",
                    help="recurrent models only: zero the LSTM state every step (tests whether memory is used)")
    a = ap.parse_args()

    by_name = {s[0]: s for s in DEFAULT_STAGES}
    stages = [by_name[n.strip()] for n in a.stages.split(",")]
    model, recurrent = load_model(a.checkpoint)
    print(f"model: {a.checkpoint}  ({'recurrent' if recurrent else 'plain PPO'})"
          + ("  [LSTM state reset every step]" if recurrent and a.reset_lstm else ""), flush=True)

    rows = [run_stage(model, recurrent, st, a) for st in stages]
    print("\n==== SUMMARY ====")
    print(f"{'stage':20s} {'wins':>8s} {'deaths':>7s} {'timeouts':>9s}")
    for name, w, d, t, n in rows:
        print(f"{name:20s} {w:>3d}/{n:<4d} {d:>7d} {t:>9d}")


if __name__ == "__main__":
    main()