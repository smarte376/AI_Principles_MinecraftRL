"""
Never Give Up (NGU) intrinsic reward for ProcDungeon v17 (Badia et al., 2020, arXiv:2002.06038).

    r_int = r_episodic * alpha,   PPO is paid beta * (r_int - running mean of r_int)

  - r_episodic = 1 / sqrt(n): n = steps the agent has spent in its current map block this episode. 
    This is the count that NGU's kNN kernel approximates.
    New places -> 1; places it keeps returning to -> small. Resets every episode.
  - alpha in [1, 5]: lifelong novelty from RND (Burda et al., 2018). Frames seen often across all of
    training get alpha = 1, so the bonus stops paying for the same-looking rooms run after run.
    alpha standardises log(RND error) with an EMA (decay 0.995, warm-up: the first batch sets it).
  - Centred: PPO gets r_int minus its running mean, so the bonus is not a reward for staying alive
    (uncentred it paid ~27 per final-stage timeout next to the +10 diamond).
  - No bonus on the step that ends an episode.
  - penalty=True (--ngu-penalty, 2026-12-19, professor's suggestion): pay only a cost for repeating,
    -beta * max(0, 1 - r_int). A new-looking block costs 0, a block it keeps standing on costs up to
    beta; nothing is ever positive, so novelty can't outbid the +10 diamond and striking it is the way
    to stop paying. With gamma 0.997 the discounted cost of all future steps is at most
    333 * (beta + 0.0005 step cost) = 1.2 for beta 0.003, below the -2 death penalty, so dying never pays.

The RND predictor trains on minibatches (128 every 4 vector steps) from a replay of recent frames.
Its networks are saved next to every checkpoint (ngu_<steps>_steps.pt) and restored on --resume.
The wrapper sits ABOVE VecMonitor, so logged returns and success rates stay extrinsic-only.

"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from stable_baselines3.common.vec_env import VecEnvWrapper


class RunningMeanStd:
    """Exponential moving mean/variance with a warm-up (update t uses decay min(ema, 1 - 1/t))."""

    def __init__(self, ema: float):
        self.mean, self.var = 0.0, 1.0
        self.ema = ema
        self.n_updates = 0

    def update(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float64)
        if x.size == 0:
            return
        self.n_updates += 1
        d = min(self.ema, 1.0 - 1.0 / self.n_updates)
        bm, bv = float(np.mean(x)), float(np.var(x))
        delta = bm - self.mean
        self.mean += (1 - d) * delta
        self.var = d * (self.var + (1 - d) * delta ** 2) + (1 - d) * bv

    @property
    def std(self):
        return float(np.sqrt(self.var) + 1e-8)

    def state_dict(self):
        return {"mean": self.mean, "var": self.var, "n_updates": self.n_updates}

    def load_state_dict(self, d):
        self.mean, self.var = float(d["mean"]), float(d["var"])
        self.n_updates = int(d.get("n_updates", 10 ** 6))


class SmallCNN(nn.Module):
    def __init__(self, in_ch=3, out_dim=64, size=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(), nn.Flatten(),
        )
        with torch.no_grad():
            n = self.conv(torch.zeros(1, in_ch, size, size)).shape[1]
        self.fc = nn.Sequential(nn.Linear(n, 256), nn.ReLU(), nn.Linear(256, out_dim))

    def forward(self, x):
        return self.fc(self.conv(x))


class NGUReward(VecEnvWrapper):
    def __init__(self, venv, beta=0.01, max_alpha=5.0, lr=1e-4, update_every=4, batch_size=128,
                 replay_size=8000, device=None, penalty=False):
        super().__init__(venv)
        self.beta = float(beta)
        self.penalty = bool(penalty)
        self.max_alpha = max_alpha
        self.update_every, self.batch_size = int(update_every), int(batch_size)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        h, w, c = venv.observation_space.spaces["image"].shape
        self.rnd_target = SmallCNN(c, 64, h).to(self.device)
        self.rnd_pred = SmallCNN(c, 64, h).to(self.device)
        for p in self.rnd_target.parameters():
            p.requires_grad = False
        self.rnd_opt = torch.optim.Adam(self.rnd_pred.parameters(), lr=lr)
        self.rnd_rms = RunningMeanStd(ema=0.995)
        self.rint_rms = RunningMeanStd(ema=0.999)  # running mean of r_int, for centring

        self.replay_size = int(replay_size)
        self.rb = np.zeros((self.replay_size, h, w, c), np.uint8)
        self.rb_n = 0
        self.rb_i = 0
        self.n_steps = 0
        self.stats = {"r_int": [], "episodic": [], "episodic_std": [], "alpha": [], "rnd_err": [], "r_int_paid": []}

    def _t(self, img):
        return torch.as_tensor(np.ascontiguousarray(img), device=self.device).permute(0, 3, 1, 2).float() / 255.0

    def pop_stats(self):
        out = {k: float(np.mean(v)) for k, v in self.stats.items() if v}
        self.stats = {k: [] for k in self.stats}
        return out

    def _add_replay(self, img, valid):
        for i in np.flatnonzero(valid):
            self.rb[self.rb_i] = img[i]
            self.rb_i = (self.rb_i + 1) % self.replay_size
            self.rb_n = min(self.rb_n + 1, self.replay_size)

    def _train(self):
        if self.rb_n < self.batch_size:
            return
        x = self._t(self.rb[np.random.randint(0, self.rb_n, size=self.batch_size)])
        loss = F.mse_loss(self.rnd_pred(x), self.rnd_target(x))
        self.rnd_opt.zero_grad()
        loss.backward()
        self.rnd_opt.step()

    # -- VecEnv API --
    def reset(self):
        return self.venv.reset()

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        self.n_steps += 1
        dones = np.asarray(dones, dtype=bool)
        img = obs["image"]  # for a finished env this is already the NEXT episode's first frame
        live = ~dones

        with torch.no_grad():
            x = self._t(img)
            err = F.mse_loss(self.rnd_pred(x), self.rnd_target(x), reduction="none").mean(-1).cpu().numpy()
        log_err = np.log(err.astype(np.float64) + 1e-12)
        self.rnd_rms.update(log_err[live])
        alpha = np.clip(1.0 + (log_err - self.rnd_rms.mean) / self.rnd_rms.std, 1.0, self.max_alpha)

        episodic = np.zeros(self.num_envs, dtype=np.float32)
        for i in np.flatnonzero(live):
            episodic[i] = 1.0 / np.sqrt(max(int(infos[i].get("cell_visits", 1)), 1))

        r_int = (episodic * alpha).astype(np.float32)
        r_int[dones] = 0.0
        if live.any():
            self.rint_rms.update(r_int[live])
        if self.penalty:
            paid = -np.maximum(0.0, 1.0 - r_int).astype(np.float32)
        else:
            paid = (r_int - self.rint_rms.mean).astype(np.float32)
        paid[dones] = 0.0
        if live.any():
            self.stats["r_int"].append(float(r_int[live].mean()))
            self.stats["episodic"].append(float(episodic[live].mean()))
            self.stats["episodic_std"].append(float(episodic[live].std()))
            self.stats["alpha"].append(float(alpha[live].mean()))
            self.stats["rnd_err"].append(float(err[live].mean()))
            self.stats["r_int_paid"].append(float(paid[live].mean()))

        self._add_replay(img, live)
        if self.n_steps % self.update_every == 0:
            self._train()
        return obs, rewards + self.beta * paid, dones, infos

    def state_dict(self):
        return {"rnd_pred": self.rnd_pred.state_dict(), "rnd_target": self.rnd_target.state_dict(),
                "rnd_opt": self.rnd_opt.state_dict(), "rnd_rms": self.rnd_rms.state_dict(),
                "rint_rms": self.rint_rms.state_dict()}

    def load_state_dict(self, d):
        self.rnd_pred.load_state_dict(d["rnd_pred"])
        self.rnd_target.load_state_dict(d["rnd_target"])
        self.rnd_opt.load_state_dict(d["rnd_opt"])
        self.rnd_rms.load_state_dict(d["rnd_rms"])
        if "rint_rms" in d:
            self.rint_rms.load_state_dict(d["rint_rms"])

    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path):
        self.load_state_dict(torch.load(path, map_location=self.device))
