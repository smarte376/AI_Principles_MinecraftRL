"""
Teach a recurrent (LSTM) agent to copy a plain PPO agent, before any reinforcement learning.

Why: a recurrent agent that starts from random actions almost never finds the diamond (our first
attempt: about 1% wins after 200k steps).  Here the LSTM agent first learns, by supervised
learning, to choose the same action probabilities as a good plain agent on recorded episodes
(see collect_demos.py).  The value head is also fitted to the returns seen in the recordings, so
the PPO stage that follows has a sensible critic and does not wreck the policy in its first updates.

Whole episodes are fed through the LSTM in order, so the memory part is trained on real sequences.
The CNN is copied from the teacher and trained gently along with the rest.

  python train_imitation.py --teacher checkpoints/stage6b2_3r_m1-4/final.zip --demos demos/teacher6b2 --name imit1

Result: checkpoints/imit1/final.zip (a recurrent model).  Check it with eval_craftium_maps.py first
(it should score close to the teacher), then continue it with PPO using run_chunks_rec.sh
(the script sees final.zip and resumes from it).
"""
import argparse
import glob
import os
import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

GAMMA = 0.99


class SpaceEnv(gym.Env):
    """Only provides the observation/action spaces (the real environment is not needed here)."""

    def __init__(self, obs=128):
        super().__init__()
        self.observation_space = gym.spaces.Box(0, 255, (obs, obs, 3), np.uint8)
        self.action_space = gym.spaces.Discrete(6)
        self._z = np.zeros((obs, obs, 3), np.uint8)

    def reset(self, seed=None, options=None):
        return self._z, {}

    def step(self, action):
        return self._z, 0.0, True, False, {}


def stack_frames(frames):
    """(T,H,W,3) uint8 -> (T,12,H,W) uint8: the 4-frame stack the agent sees, oldest frame first,
    zeros before the start of the episode (same as VecFrameStack + VecTransposeImage)."""
    f = torch.from_numpy(frames).permute(0, 3, 1, 2)
    T, _, H, W = f.shape
    out = torch.zeros(T, 12, H, W, dtype=torch.uint8)
    for k in range(4):
        shift = 3 - k
        if T > shift:
            out[shift:, 3 * k:3 * k + 3] = f[:T - shift]
    return out


def load_episodes(folder, max_len):
    eps = []
    for path in sorted(glob.glob(os.path.join(folder, "ep_*.npz"))):
        d = np.load(path)
        T = min(len(d["frames"]), max_len)
        fr = d["frames"][:T]
        probs = d["probs"][:T]
        final = float(d["final_reward"])
        # return seen from each step: the final reward discounted back from the end of the episode
        ret = final * GAMMA ** (np.arange(T)[::-1])
        if len(d["frames"]) > T:      # cut episode: the end is unknown, do not train the value on it
            ret = np.full(T, np.nan, dtype=np.float64)
        eps.append(dict(frames=fr, probs=probs, ret=ret.astype(np.float32), won=bool(d["won"])))
    return eps


def make_batch(eps, idx, device):
    L = max(len(eps[i]["frames"]) for i in idx)
    B = len(idx)
    obs = torch.zeros(B, L, 12, *eps[idx[0]]["frames"].shape[1:3], dtype=torch.uint8)
    probs = torch.full((B, L, 6), 1.0 / 6, dtype=torch.float32)
    ret = torch.zeros(B, L)
    mask = torch.zeros(B, L)
    vmask = torch.zeros(B, L)
    for b, i in enumerate(idx):
        e = eps[i]
        T = len(e["frames"])
        obs[b, :T] = stack_frames(e["frames"])
        probs[b, :T] = torch.from_numpy(e["probs"])
        mask[b, :T] = 1
        if not np.isnan(e["ret"]).any():
            ret[b, :T] = torch.from_numpy(e["ret"])
            vmask[b, :T] = 1
    obs = obs.reshape(B * L, *obs.shape[2:]).to(device)
    return obs, probs.reshape(B * L, 6).to(device), ret.reshape(-1).to(device), \
        mask.reshape(-1).to(device), vmask.reshape(-1).to(device), B, L


def forward(policy, obs, n_seq):
    """Whole sequences in order, LSTM state starting at zero: returns action logits and values."""
    dev = obs.device
    layers, hid = policy.lstm_actor.num_layers, policy.lstm_actor.hidden_size
    z = lambda: torch.zeros(layers, n_seq, hid, device=dev)
    starts = torch.zeros(obs.shape[0], device=dev)       # no resets inside a sequence
    features = policy.extract_features(obs)
    latent_pi, _ = policy._process_sequence(features, (z(), z()), starts, policy.lstm_actor)
    latent_vf, _ = policy._process_sequence(features, (z(), z()), starts, policy.lstm_critic)
    latent_pi = policy.mlp_extractor.forward_actor(latent_pi)
    latent_vf = policy.mlp_extractor.forward_critic(latent_vf)
    logits = policy.action_net(latent_pi)
    values = policy.value_net(latent_vf).squeeze(-1)
    return logits, values


def run_epoch(model, eps, order, a, device, opt=None):
    pol = model.policy
    train = opt is not None
    pol.set_training_mode(train)
    tot = dict(kl=0.0, agree=0.0, vmse=0.0, n=0.0, vn=0.0)
    for s in range(0, len(order), a.batch_eps):
        idx = order[s:s + a.batch_eps]
        obs, tprobs, ret, mask, vmask, B, L = make_batch(eps, idx, device)
        with torch.set_grad_enabled(train):
            logits, values = forward(pol, obs, B)
            logp = F.log_softmax(logits, dim=-1)
            kl = (tprobs * (torch.log(tprobs.clamp_min(1e-8)) - logp)).sum(-1)
            pl = (kl * mask).sum() / mask.sum()
            vl = (((values - ret) ** 2) * vmask).sum() / vmask.sum().clamp_min(1.0)
            loss = pl + a.value_weight * vl
        if train:
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            agree = ((logits.argmax(-1) == tprobs.argmax(-1)).float() * mask).sum()
        tot["kl"] += float((kl.detach() * mask).sum())
        tot["agree"] += float(agree)
        tot["n"] += float(mask.sum())
        tot["vmse"] += float((((values.detach() - ret) ** 2) * vmask).sum())
        tot["vn"] += float(vmask.sum())
        del obs, tprobs, ret, mask, vmask, logits, values, loss
    return tot["kl"] / tot["n"], tot["agree"] / tot["n"], tot["vmse"] / max(tot["vn"], 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, help="plain PPO .zip (its CNN is copied)")
    ap.add_argument("--demos", required=True, help="folder made by collect_demos.py")
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-eps", type=int, default=4, help="episodes per update (lower it if the GPU runs out of memory)")
    ap.add_argument("--max-len", type=int, default=900)
    ap.add_argument("--lr-cnn", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--value-weight", type=float, default=0.1)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--lstm-size", type=int, default=256)
    ap.add_argument("--obs", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if a.device == "auto" else a.device))

    eps = load_episodes(a.demos, a.max_len)
    assert len(eps) >= 10, f"only {len(eps)} episodes in {a.demos}"
    perm = rng.permutation(len(eps))
    n_val = max(2, int(len(eps) * a.val_frac))
    val_idx, train_idx = list(perm[:n_val]), list(perm[n_val:])
    steps = sum(len(e["frames"]) for e in eps)
    wins = sum(e["won"] for e in eps)
    print(f"{len(eps)} episodes, {steps} steps, teacher won {wins}/{len(eps)}; train {len(train_idx)} / val {len(val_idx)}; device {device}")

    venv = VecFrameStack(DummyVecEnv([lambda: SpaceEnv(a.obs)] * 4), 4)
    model = RecurrentPPO("CnnLstmPolicy", venv, n_steps=256, batch_size=512, n_epochs=4,
                         learning_rate=1e-4, gamma=GAMMA, ent_coef=0.003, target_kl=0.02,
                         policy_kwargs=dict(lstm_hidden_size=a.lstm_size), device=device, verbose=0)
    teacher = PPO.load(a.teacher, device="cpu")
    model.policy.features_extractor.load_state_dict(teacher.policy.features_extractor.state_dict())
    print(f"copied the CNN from {a.teacher}")
    del teacher

    pol = model.policy
    cnn_params = list(pol.features_extractor.parameters())
    cnn_ids = {id(p) for p in cnn_params}
    other = [p for p in pol.parameters() if id(p) not in cnn_ids]
    opt = torch.optim.Adam([dict(params=cnn_params, lr=a.lr_cnn), dict(params=other, lr=a.lr_head)])

    out_dir = os.path.join("checkpoints", a.name)
    os.makedirs(out_dir, exist_ok=True)
    best = 1e9
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        order = [int(i) for i in rng.permutation(train_idx)]
        tkl, tag, tv = run_epoch(model, eps, order, a, device, opt)
        vkl, vag, vv = run_epoch(model, eps, val_idx, a, device, None)
        print(f"epoch {ep:2d}/{a.epochs}  train KL {tkl:.3f} agree {tag:.2f} | val KL {vkl:.3f} agree {vag:.2f} "
              f"value MSE {vv:.2f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if vkl < best:
            best = vkl
            model.num_timesteps = 0
            pol.set_training_mode(False)
            model.save(os.path.join(out_dir, "final"))
            print(f"           saved checkpoints/{a.name}/final.zip (best val KL so far)", flush=True)
    print(f"done. best val KL {best:.3f}")


if __name__ == "__main__":
    main()