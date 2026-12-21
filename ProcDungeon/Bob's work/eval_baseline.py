"""
Evaluate a saved PPO checkpoint on dungeons it has never seen (new diamond
placements), with random headings each episode.

  python eval_baseline.py --checkpoint checkpoints/obs128_d1.0-1.5/ppo_100000_steps.zip
  python eval_baseline.py --checkpoint ... --dmin 3 --dmax 5     # harder: farther diamond

Use the same --obs the model was trained with.
"""
import argparse

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from train_baseline import OneRoomEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--obs", type=int, default=128)
    ap.add_argument("--dmin", type=float, default=1.0)
    ap.add_argument("--dmax", type=float, default=1.5)
    ap.add_argument("--seeds", type=int, default=10, help="number of new dungeons")
    ap.add_argument("--eps-per-seed", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=100_000, help="far from the training seeds")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--rooms", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--corridor", type=int, default=2)
    ap.add_argument("--spokes", type=int, default=1)
    a = ap.parse_args()

    model = PPO.load(a.checkpoint)
    wins, lens = [], []
    for s in range(a.seeds):
        seed = a.seed0 + s
        venv = VecFrameStack(DummyVecEnv([lambda: OneRoomEnv(
            seed, a.dmin, a.dmax, obs=a.obs, max_agent_steps=a.max_steps, rooms=a.rooms,
            corridor=a.corridor, spokes=a.spokes)]), 4)
        obs = venv.reset()
        done_eps, ep_len, seed_wins = 0, 0, 0
        while done_eps < a.eps_per_seed:
            action, _ = model.predict(obs, deterministic=a.deterministic)
            obs, _, dones, infos = venv.step(action)
            ep_len += 1
            if dones[0]:
                won = bool(infos[0].get("is_success", False))
                wins.append(won); lens.append(ep_len)
                seed_wins += won
                done_eps += 1
                ep_len = 0
        venv.close()
        print(f"dungeon {seed}: {seed_wins}/{a.eps_per_seed} wins")

    print(f"\nsuccess rate on unseen dungeons: {np.mean(wins):.2f}  "
          f"({sum(wins)}/{len(wins)})   mean episode length: {np.mean(lens):.0f} agent steps")


if __name__ == "__main__":
    main()
