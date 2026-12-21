"""
Recurrent PPO (LSTM) on Craftium dungeons: the memory test.

Why: the plain PPO agent (4 stacked frames, no memory) loops in long dungeons: it goes through a
corridor, turns right, goes back, and repeats.  An LSTM can remember what it has already tried.

Warm start: a recurrent agent trained from scratch failed in earlier attempts, so here the CNN
(the part that learns to see the diamond, walls and corridors) is COPIED from a trained plain PPO
model.  The LSTM and the action/value heads start new and have to be learned.  The input is the
same 4-frame stack as the plain agent, so the CNN weights fit.

  # first chunk: copy the CNN from a plain PPO model, keep it frozen while the LSTM settles
  python train_recurrent.py --init-from checkpoints/stage6a_monsters_2-3r/final.zip --freeze-cnn \
      --name rec1 --total 40000 --chunk 40000 --gen-rooms 3 --monsters-min 1 --monsters-max 2 --monster-types default
  # later chunks: continue from the recurrent model, CNN trainable
  python train_recurrent.py --resume checkpoints/rec1/final.zip --name rec1 --total 800000 --chunk 40000 ...

Normally run it through run_chunks_rec.sh, which does exactly this.  Exit code 3 = target reached.
Same environment options as train_baseline.py (it uses the same make_fn / CraftiumMapEnv).
"""
import argparse
import os

from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack

from train_baseline import make_fn


def set_cnn_trainable(model, trainable):
    for p in model.policy.features_extractor.parameters():
        p.requires_grad_(trainable)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--total", type=int, required=True, help="overall step target (a resumed model's steps count)")
    ap.add_argument("--max-steps", type=int, default=800, help="agent steps per episode")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--obs", type=int, default=128)
    ap.add_argument("--name", required=True)
    ap.add_argument("--init-from", default=None, help="plain PPO .zip to copy the CNN from (new run)")
    ap.add_argument("--resume", default=None, help="recurrent .zip to continue from")
    ap.add_argument("--freeze-cnn", action="store_true", help="keep the CNN fixed for this chunk (use for the first chunk only)")
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--target-kl", type=float, default=0.02)
    ap.add_argument("--lstm-size", type=int, default=256)
    # environment (same meaning as in train_baseline.py)
    ap.add_argument("--gen-rooms", default="3", help="rooms per dungeon: a number or a range like 2-4")
    ap.add_argument("--room-min", type=int, default=7)
    ap.add_argument("--room-max", type=int, default=15)
    ap.add_argument("--monsters-min", type=int, default=0)
    ap.add_argument("--monsters-max", type=int, default=0)
    ap.add_argument("--monster-types", default="default")
    ap.add_argument("--kill-reward", type=float, default=0.0)
    ap.add_argument("--rebuild-every", type=int, default=25)
    a = ap.parse_args()

    gen = dict(n_rooms=a.gen_rooms, room_min=a.room_min, room_max=a.room_max,
               monsters_max=a.monsters_max, rebuild_every=a.rebuild_every,
               monsters_min=a.monsters_min, monster_types=a.monster_types, kill_reward=a.kill_reward)
    venv = SubprocVecEnv([make_fn(i, a.seed, 0, 0, a.max_steps, a.obs, 4, 2, 1, None, gen)
                          for i in range(a.n_envs)])
    venv = VecFrameStack(venv, 4)

    if a.resume:
        model = RecurrentPPO.load(a.resume, env=venv, tensorboard_log="tb_baseline")
        print(f"resumed from {a.resume} at {model.num_timesteps} steps")
        model.ent_coef = a.ent_coef
        model.learning_rate = a.lr
        model.lr_schedule = lambda _progress: a.lr
        model.target_kl = a.target_kl
    else:
        model = RecurrentPPO(
            "CnnLstmPolicy", venv,
            n_steps=256, batch_size=512, n_epochs=4,
            learning_rate=a.lr, gamma=0.99, ent_coef=a.ent_coef, target_kl=a.target_kl,
            policy_kwargs=dict(lstm_hidden_size=a.lstm_size),
            tensorboard_log="tb_baseline", verbose=1,
        )
        if a.init_from:
            src = PPO.load(a.init_from, device="cpu")
            model.policy.features_extractor.load_state_dict(src.policy.features_extractor.state_dict())
            print(f"copied the CNN from {a.init_from}")
    set_cnn_trainable(model, not a.freeze_cnn)
    print("CNN trainable:", not a.freeze_cnn, "| device:", model.device)

    ckpt_dir = os.path.join("checkpoints", a.name)
    ckpt = CheckpointCallback(save_freq=max(1, 50_000 // a.n_envs), save_path=ckpt_dir, name_prefix="rec")
    remaining = a.total - model.num_timesteps
    if remaining <= 0:
        print("already at or past --total; nothing to do")
        venv.close()
        raise SystemExit(3)
    steps = min(remaining, a.chunk) if a.chunk else remaining
    model.learn(steps, callback=ckpt, tb_log_name=a.name, reset_num_timesteps=not a.resume)
    # Collapse guard (same as train_baseline.py): entropy_loss below about -1.3 means the policy
    # has gone back to near-random actions; never let that overwrite final.zip.
    ent = model.logger.name_to_value.get("train/entropy_loss")
    # Not active in the first 200k steps: the new LSTM/heads start near-random (entropy_loss -1.79)
    # and need time to learn, so a high randomness early on is normal and not a collapse.
    if ent is not None and ent < -1.3 and model.num_timesteps > 200_000:
        model.save(os.path.join(ckpt_dir, f"COLLAPSED_{model.num_timesteps}"))
        print(f"POLICY COLLAPSED (entropy_loss {ent:.2f}); saved as COLLAPSED_{model.num_timesteps}.zip, "
              f"final.zip left as it was. Stopping.")
        venv.close()
        raise SystemExit(4)
    model.save(os.path.join(ckpt_dir, "final"))
    model.save(os.path.join(ckpt_dir, f"chunk_{model.num_timesteps}"))
    venv.close()


if __name__ == "__main__":
    main()