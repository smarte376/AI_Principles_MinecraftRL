"""
Test an agent on dungeons made by Craftium's OWN random map generator (not ours),
with monsters turned off.  No training: this shows how big the gap is between our
hand-built hub maps and the real thing.

Craftium's generator has no seed argument; it uses numpy's global random state, so we
call np.random.seed(seed) before building each dungeon.  Same seed = same dungeon.

  python eval_craftium_maps.py --checkpoint checkpoints/stage4c2_hub_s3/final.zip --n-rooms 2
  python eval_craftium_maps.py --checkpoint ... --n-rooms 3 --seeds 10 --eps-per-seed 2
  python eval_craftium_maps.py --checkpoint ... --n-rooms 4 --room-min 7 --room-max 11

For each dungeon the player layer of the map is saved to craftium_maps/map_<rooms>r_<seed>.txt
so we can look at what was generated ('@' player, 'O' diamond).
Use the same --obs the model was trained with (128).
"""
import argparse

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from craftium_env import CraftiumMapEnv


class MirrorEnv(gym.Wrapper):
    """Left-right mirror: the agent sees each frame flipped and its turn-right / turn-left actions
    are swapped before they reach the game.  It plays a mirror-image dungeon, so an agent that always
    takes the right-hand exit takes the left-hand one in the real map.  Action indices (ACTIONS in
    train_baseline): 0 forward, 1 turn right, 2 turn left, 3 look down, 4 look up, 5 attack."""
    SWAP = {1: 2, 2: 1}

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        return np.ascontiguousarray(obs[:, ::-1]), info

    def step(self, action):
        action = self.SWAP.get(int(action), int(action))
        obs, r, term, trunc, info = self.env.step(action)
        return np.ascontiguousarray(obs[:, ::-1]), r, term, trunc, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n-rooms", type=int, default=2)
    ap.add_argument("--obs", type=int, default=128)
    ap.add_argument("--seeds", type=int, default=6, help="number of different dungeons")
    ap.add_argument("--eps-per-seed", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=500_000, help="500000 or more: never a training dungeon")
    ap.add_argument("--max-steps", type=int, default=800, help="agent steps per episode")
    ap.add_argument("--room-min", type=int, default=7)
    ap.add_argument("--room-max", type=int, default=15)
    ap.add_argument("--monsters-max", type=int, default=0, help="max monsters per room (0 = none)")
    ap.add_argument("--monsters-min", type=int, default=0, help="min monsters per room (none in the start room)")
    ap.add_argument("--monster-types", default="a", help="letters allowed: a=sand_monster b=spider c=stone_monster d=mese_monster")
    ap.add_argument("--kill-reward", type=float, default=0.0, help="Craftium's reward for a kill (its default is 0.5)")
    ap.add_argument("--mirror", action="store_true",
                    help="play a left-right mirror image of every dungeon (tests a right-turn bias)")
    a = ap.parse_args()

    # Plain PPO and recurrent (LSTM) models are both accepted: the saved file says which it is.
    import io
    import zipfile
    import torch
    with zipfile.ZipFile(a.checkpoint) as z:
        weights = torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu", weights_only=True)
    recurrent = any("lstm" in k for k in weights)     # only recurrent models have LSTM weights
    if recurrent:
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO.load(a.checkpoint)
        print("recurrent model (LSTM state is carried between steps and reset at each episode start)")
    else:
        model = PPO.load(a.checkpoint)
    wins, lens, deaths = [], [], 0
    for s in range(a.seeds):
        seed = a.seed0 + s
        def make():
            env = CraftiumMapEnv(
                seed, a.n_rooms, obs=a.obs, max_agent_steps=a.max_steps,
                room_min=a.room_min, room_max=a.room_max, monsters_max=a.monsters_max,
                monsters_min=a.monsters_min, monster_types=a.monster_types, kill_reward=a.kill_reward,
                map_dir="craftium_maps", heldout=True)
            return MirrorEnv(env) if a.mirror else env
        venv = VecFrameStack(DummyVecEnv([make]), 4)
        obs = venv.reset()
        done_eps, ep_len, seed_wins = 0, 0, 0
        lstm_state, episode_start = None, np.ones((1,), dtype=bool)
        acts = np.zeros(6)       # how often each action was chosen this episode (agent's own view)
        while done_eps < a.eps_per_seed:
            if recurrent:
                action, lstm_state = model.predict(obs, state=lstm_state, episode_start=episode_start,
                                                   deterministic=False)
            else:
                action, _ = model.predict(obs, deterministic=False)
            obs, _, dones, infos = venv.step(action)
            episode_start = dones
            ep_len += 1
            acts[int(action[0])] += 1
            if dones[0]:
                won = bool(infos[0].get("is_success", False))
                died = bool(infos[0].get("died", False))
                wins.append(won); lens.append(ep_len)
                seed_wins += won
                deaths += died
                done_eps += 1
                # turning: right = action 1, left = action 2 (agent's own view; swapped in the game if --mirror)
                print(f"  ep: {'WIN' if won else ('DIED' if died else 'timeout'):7s} steps={ep_len:4d}  "
                      f"turn right {acts[1] / ep_len:4.0%}  turn left {acts[2] / ep_len:4.0%}  "
                      f"forward {acts[0] / ep_len:4.0%}  attack {acts[5] / ep_len:4.0%}", flush=True)
                ep_len = 0
                acts[:] = 0
        venv.close()
        print(f"dungeon {seed} ({a.n_rooms} rooms): {seed_wins}/{a.eps_per_seed} wins")

    print(f"\nsuccess rate on Craftium dungeons ({a.n_rooms} rooms, monsters {a.monsters_min}-{a.monsters_max} "
          f"per room, types '{a.monster_types}'): "
          f"{np.mean(wins):.2f}  ({sum(wins)}/{len(wins)})   mean episode length: {np.mean(lens):.0f} agent steps   "
          f"deaths: {deaths}/{len(wins)}")


if __name__ == "__main__":
    main()