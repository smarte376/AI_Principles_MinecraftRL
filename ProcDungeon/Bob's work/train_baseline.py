"""
Baseline: plain PPO + 4-frame stack, raw pixels, sparse reward (+10 for striking the
diamond), one small room. No LSTM, no color masks, no shaping.

Findings baked in (from our tests):
  * the frame returned by reset() is stale and the camera takes ~3 steps to settle,
    so reset() here waits RESET_WAIT no-op steps and returns the last frame
  * raw actions: 1 forward, 5 attack, 6 turn right, 7 turn left, 8 look up, 9 look down
  * the Lua edit gives every episode a random heading and level pitch

Quick pipeline test:  python train_baseline.py --n-envs 2 --total 4000 --name test
Real run:             python train_baseline.py --n-envs 8 --total 1000000 --name base_d1.5-2.5
"""
import argparse
import os

import gymnasium as gym
import numpy as np
import craftium
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack

from one_room_map import make_one_room_map
from two_room_map import make_two_room_map
from hub_map import make_hub_map

# agent action index -> raw craftium action
ACTIONS = [1, 6, 7, 9, 8, 5]      # forward, turn right, turn left, look down, look up, attack
RESET_WAIT = 5                    # no-op steps after reset (stale frame + camera settle)


class OneRoomEnv(gym.Env):
    def __init__(self, seed, dmin, dmax, obs=64, frameskip=4, max_agent_steps=300, rooms=1, corridor=2, spokes=1, bend=None):
        super().__init__()
        self.frameskip, self.max_agent_steps = frameskip, max_agent_steps
        if rooms == 3:   # hub with corridors to rooms; diamond at the center of one room
            amap = make_hub_map(seed=seed, wall_height=5, corridor=corridor, n_spokes=spokes, bend=bend)
        elif rooms == 2:   # dmin/dmax = diamond distance from the doorway of room B
            amap = make_two_room_map(seed=seed, wall_height=5, dmin=dmin, dmax=dmax)
        else:            # dmin/dmax = diamond distance from the player
            amap = make_one_room_map(seed=seed, wall_height=5, dmin=dmin, dmax=dmax)
        self.raw = craftium.make_dungeon_env(
            ascii_map=amap,
            return_map_str=False, obs_width=obs, obs_height=obs,
        )
        self.observation_space = gym.spaces.Box(0, 255, (obs, obs, 3), np.uint8)
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self.t = 0

    def reset(self, seed=None, options=None):
        self.raw.reset()
        obs = None
        for _ in range(RESET_WAIT):
            obs, *_ = self.raw.step(0)
        self.t = 0
        return obs, {}

    def step(self, action):
        raw_a = ACTIONS[int(action)]
        total, term, trunc, obs = 0.0, False, False, None
        for _ in range(self.frameskip):
            obs, r, term, trunc, _ = self.raw.step(raw_a)
            total += float(r)
            if term or trunc:
                break
        self.t += 1
        won = total >= 5.0
        if self.t >= self.max_agent_steps and not (term or trunc):
            trunc = True
        done = term or trunc
        info = {"is_success": won} if done else {}
        return obs, total, bool(term), bool(trunc), info

    def close(self):
        self.raw.close()


def make_fn(rank, base_seed, dmin, dmax, max_steps, obs, rooms=1, corridor=2, spokes=1, bend=None, gen=None):
    def _f():
        if rooms == 4:   # Craftium's own generator (see craftium_env.py)
            from craftium_env import CraftiumMapEnv
            return Monitor(CraftiumMapEnv(base_seed + rank, gen['n_rooms'], obs=obs, max_agent_steps=max_steps,
                                          room_min=gen['room_min'], room_max=gen['room_max'],
                                          monsters_max=gen['monsters_max'], rebuild_every=gen['rebuild_every'],
                                          monsters_min=gen.get('monsters_min', 0),
                                          monster_types=gen.get('monster_types', 'a'),
                                          kill_reward=gen.get('kill_reward', 0.0)))
        return Monitor(OneRoomEnv(base_seed + rank, dmin, dmax, obs=obs, max_agent_steps=max_steps, rooms=rooms,
                                corridor=corridor, spokes=spokes, bend=bend))
    return _f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--total", type=int, default=1_000_000)
    ap.add_argument("--dmin", type=float, default=1.5)
    ap.add_argument("--dmax", type=float, default=2.5)
    ap.add_argument("--max-steps", type=int, default=300, help="agent steps per episode")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--obs", type=int, default=64, help="image width/height (try 128)")
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--resume", default=None, help="path to a checkpoint .zip to continue from")
    ap.add_argument("--chunk", type=int, default=0, help="train at most this many steps, save final.zip, then exit (0 = no limit)")
    ap.add_argument("--lr", type=float, default=None, help="learning rate (default: 3e-4 for a new run, unchanged when resuming)")
    ap.add_argument("--target-kl", type=float, default=None, help="stop a PPO update early if the policy changes more than this (e.g. 0.02)")
    ap.add_argument("--rooms", type=int, default=1, choices=[1, 2, 3, 4], help="1 = one room, 2 = two rooms joined by a corridor, 3 = hub with corridors to rooms, 4 = Craftium's own random dungeons")
    ap.add_argument("--gen-rooms", default="2", help="rooms=4: rooms per Craftium dungeon, a number (3) or a range (2-4)")
    ap.add_argument("--room-min", type=int, default=7, help="rooms=4: smallest room size")
    ap.add_argument("--room-max", type=int, default=15, help="rooms=4: largest room size")
    ap.add_argument("--monsters-max", type=int, default=0, help="rooms=4: max monsters per room (0 = none)")
    ap.add_argument("--rebuild-every", type=int, default=25, help="rooms=4: build a new dungeon every N episodes")
    ap.add_argument("--corridor", type=int, default=2, help="rooms=3: corridor length in cells")
    ap.add_argument("--bend", type=int, default=-1, help="rooms=3: -1 = straight corridors; 0 or more = L-shaped corridors (the diamond is hidden from the hub), value = length of the second leg")
    ap.add_argument("--spokes", type=int, default=1, help="rooms=3: number of rooms off the hub (1-4)")
    ap.add_argument("--ent-coef", type=float, default=0.01, help="exploration bonus; raise (e.g. 0.03) to make the agent try more actions")
    ap.add_argument("--monsters-min", type=int, default=0, help="rooms=4: min monsters per room (none in the start room)")
    ap.add_argument("--monster-types", default="a", help="rooms=4: letters of the monster types allowed: a=sand_monster, b=spider, c=stone_monster, d=mese_monster (e.g. a or ab)")
    ap.add_argument("--kill-reward", type=float, default=0.0, help="rooms=4: reward for killing a monster (Craftium's own default is 0.5)")
    a = ap.parse_args()

    venv = SubprocVecEnv([make_fn(i, a.seed, a.dmin, a.dmax, a.max_steps, a.obs, a.rooms, a.corridor, a.spokes, None if a.bend < 0 else a.bend,
                                    dict(n_rooms=a.gen_rooms, room_min=a.room_min, room_max=a.room_max,
                                         monsters_max=a.monsters_max, rebuild_every=a.rebuild_every,
                                         monsters_min=a.monsters_min, monster_types=a.monster_types,
                                         kill_reward=a.kill_reward))
                         for i in range(a.n_envs)])
    venv = VecFrameStack(venv, 4)

    if a.resume:
        model = PPO.load(a.resume, env=venv, tensorboard_log="tb_baseline")
        print(f"resumed from {a.resume} at {model.num_timesteps} steps")
        model.ent_coef = a.ent_coef
        if a.lr is not None:
            model.learning_rate = a.lr
            model.lr_schedule = lambda _progress: a.lr
        model.target_kl = a.target_kl
    else:
        model = PPO(
            "CnnPolicy", venv,
            n_steps=256, batch_size=256, n_epochs=4,
            learning_rate=3e-4, gamma=0.99, ent_coef=a.ent_coef,
            tensorboard_log="tb_baseline", verbose=1,
        )
    print("device:", model.device)

    ckpt_dir = os.path.join("checkpoints", a.name)
    ckpt = CheckpointCallback(save_freq=max(1, 50_000 // a.n_envs), save_path=ckpt_dir, name_prefix="ppo")
    remaining = a.total - model.num_timesteps   # --total is the overall target
    if remaining <= 0:
        print("already at or past --total; nothing to do")
        venv.close()
        raise SystemExit(3)
    steps = min(remaining, a.chunk) if a.chunk else remaining
    model.learn(steps, callback=ckpt, tb_log_name=a.name,
                reset_num_timesteps=not a.resume)
    # Collapse guard: when the policy collapses toward random actions, entropy_loss (= minus the
    # entropy) falls to about -1.4 or lower (the maximum for 6 actions is -1.79).  Healthy runs
    # sit between about -0.4 and -1.0.  A collapsed model must never overwrite final.zip.
    ent = model.logger.name_to_value.get("train/entropy_loss")
    if ent is not None and ent < -1.3:
        model.save(os.path.join(ckpt_dir, f"COLLAPSED_{model.num_timesteps}"))
        print(f"POLICY COLLAPSED (entropy_loss {ent:.2f}); saved as COLLAPSED_{model.num_timesteps}.zip, "
              f"final.zip left as it was. Stopping.")
        venv.close()
        raise SystemExit(4)
    model.save(os.path.join(ckpt_dir, "final"))
    # keep every chunk's model too, so a later collapse never overwrites the last good one
    model.save(os.path.join(ckpt_dir, f"chunk_{model.num_timesteps}"))
    venv.close()


if __name__ == "__main__":
    main()