"""
ProcDungeon v17.3: PPO no LSTM + NGU, sparse task reward

Observation (all from the agent's own experience this episode, nothing about the diamond or a route):
  - 64x64 RGB frame -> IMPALA CNN (256)
  - 13x13 egocentric grid -> small CNN (128), 3 channels:
      walls the CAMERA HAS SEEN this episode (91 deg view cone, line of sight stops at walls),
      which blocks it has seen, and where it has walked. Unseen blocks are blank, so walking
      backwards into rooms it never looked at tells it nothing.
  - 16 status numbers -> MLP (32): HP estimate, pitch, recent damage, time used, blocks visited,
    recent kill, previous action (8, one-hot), steps since it last reached a new block, visits to
    its current block (the last 10 let it notice it is stuck in a turning loop).
  The 416 joined features go through LayerNorm to separate policy and value MLPs (256-64-64, ReLU).
Actions (8): nothing, forward, backward, punch, look right/left/down/up, ~6.7 deg per look step (v17.3c, was
12.3: timeout videos showed swings landing on the floor block next to the diamond). Looking down is capped at
5 steps (~34 deg; was 60) so it still sees corridors, yet can punch the diamond up close.
Reward: +10 diamond, Craftium's +0.5 per kill, -0.05 per HP lost (patch_craftium_damage.py), -2 on death,
-0.0005 per step, plus 0.01 x NGU (ngu.py). The BFS maze distance is computed for logging only.
Also: fresh map every episode, 5-stage success-gated curriculum, 25% easier-stage episodes, Luanti sync
mode, lr decays on the final stage, timeouts treated as terminal.

v17.2 checkpoints (full wall grid) need the frozen Proc_Dungeon_train_v17_2.py.

Train:
    python Proc_Dungeon_train_v17.py --run-name ppo-procdungeon-v17-3 --num-envs 10 --max-monsters 3 $FLAGS
Resume:
    python Proc_Dungeon_train_v17.py --run-name ppo-procdungeon-v17-3 --resume run-logs/ppo-procdungeon-v17-3/checkpoints/ppo_XXXX_steps.zip --num-envs 10 --max-monsters 3 $FLAGS
Evaluate a checkpoint on the 50 held-out maps:
    python Proc_Dungeon_train_v17.py --eval run-logs/ppo-procdungeon-v17-3/checkpoints/ppo_XXXX_steps.zip --max-monsters 3 $FLAGS
"""

import glob
import json
import math
import os
import shutil
import socket
import struct
import subprocess
import time
from argparse import ArgumentParser
from collections import deque

import craftium
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

from stable_baselines3 import PPO
from stable_baselines3.common import logger
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from dungeon_actions import DungeonEightActions
from dungeon_levels import (DEFAULT_STAGES, EVAL_STAGES, HELDOUT_SEED_BASE, Curriculum, DungeonLayout,
                            generate_map, new_training_seed, stage_index_from_state)


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------
def build_parser():
    p = ArgumentParser()
    p.add_argument("--run-name", default="ppo-procdungeon-v17-3")
    p.add_argument("--num-envs", type=int, default=6, help="Parallel Luanti instances (10 fits S's machine)")
    p.add_argument("--total-timesteps", type=int, default=10_000_000, help="Steps to train (added to a resumed run)")
    p.add_argument("--max-monsters", type=int, default=3,
                   help="Hard cap on monsters per map, applied to every stage AND to --eval (benchmark: 3)")
    p.add_argument("--luanti-env", action="append", default=[],
                   help="Extra KEY=VALUE environment variable for the Luanti processes (repeatable)")
    p.add_argument("--resume", default=None, help="Checkpoint .zip to continue training from")
    p.add_argument("--lr", type=float, default=2e-4, help="Constant until the final stage, then decays")
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--ngu-penalty", action="store_true",
                   help="NGU as a cost for repeating places only (never positive) instead of a centred bonus")
    p.add_argument("--eval", default=None, help="Checkpoint .zip to evaluate on held-out maps (no training)")
    p.add_argument("--eval-episodes", type=int, default=50)
    p.add_argument("--eval-stage", type=int, default=len(DEFAULT_STAGES) - 1,
                   help="stage index for --eval: " + ", ".join(f"{i}={s[0]}" for i, s in enumerate(EVAL_STAGES)))
    p.add_argument("--eval-deterministic", action="store_true")
    p.set_defaults(start_stage=0)  # not a flag: a resumed run continues at its saved curriculum stage
    return p


RUNS_DIR = "./run-logs/"
SEED = 0
FRAMESKIP = 4
FPS_MAX = 200            # Luanti fps cap per env (Craftium default)
MOUSE_MOV = 0.1875       # v17.3c: 6 mouse pixels = ~6.7 deg per look/turn step (was 0.35 = 11 px = 12.34 deg,
                         # measured on S's Luanti). Craftium sends int(MOUSE_MOV * 32) pixels for a 64 px image.
SERVER_STEP = 0.02       # sync mode: game seconds per Luanti frame
INIT_FRAMES = 60         # frames Craftium waits after each Luanti launch
MAX_DOWN_DEG = 33.0      # 5 look-down steps of ~6.7 deg = ~34 deg. (v17.3's 2 x 12.34 deg could not reach the diamond
                         # closer than 1.2 blocks; v17.3b: 3 steps. 2x item hitbox, eye 1.625, reach 4.)
MAX_UP_DEG = 10.0        # blocks looking up once past 10 deg: 2 up steps (~13.5 deg) at most
MAP_RADIUS = 6           # 13x13 egocentric grid
VIEW_RANGE = 16.0        # blocks the camera's view cone reveals walls to
FOV_DEG = 91.0           # Luanti fov 72, widened x sqrt(1.6) for square images (camera.cpp)
# Reward
DAMAGE_REWARD = -0.05    
DEATH_PENALTY = -2.0
STEP_PENALTY = -0.0005
NGU_BETA = 0.01
NGU_PENALTY_BETA = 0.003  # --ngu-penalty: repeat cost per step (see ngu.py for why it stays below death)
# PPO
GAMMA = 0.997
GAE_LAMBDA = 0.95
N_STEPS = 512
BATCH_SIZE = 1024
N_EPOCHS = 4
# Curriculum / logging
PROMOTE_SUCCESS = 0.6            # monster-free stages
PROMOTE_SUCCESS_MONSTERS = 0.4
PROMOTE_WINDOW = 200
EASIER_FRAC = 0.25
WINDOW = 200
CHECKPOINT_EVERY = 100_000
RECV_TIMEOUT_S = 120     # a Luanti that sends nothing for this long is treated as hung and restarted


def parse_args():
    return build_parser().parse_args()


EYE_HEIGHT = 1.625
DIAMOND_HALF = 0.44
PUNCH_RANGE = 4.0


def punch_hits_diamond(px, py, pz, fx, fz, pitch_deg, gx, gz, half_y):
    """Slab test of the look ray against the diamond's box (box centre gx, py + 0.44, gz)."""
    p = math.radians(pitch_deg)
    d = (fx * math.cos(p), -math.sin(p), fz * math.cos(p))
    o = (px, py + EYE_HEIGHT, pz)
    c = (gx, py + DIAMOND_HALF, gz)
    h = (DIAMOND_HALF, half_y, DIAMOND_HALF)
    t0, t1 = 0.0, PUNCH_RANGE
    for i in range(3):
        if abs(d[i]) < 1e-9:
            if abs(o[i] - c[i]) > h[i]:
                return False
            continue
        a, b = (c[i] - h[i] - o[i]) / d[i], (c[i] + h[i] - o[i]) / d[i]
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
        if t0 > t1:
            return False
    return True

AIM_FRAMES_DIR = os.environ.get("V17_AIM_FRAMES", "")


def save_aim_frames(before, after, name):
    try:
        from PIL import Image
        imgs = []
        for im in (before, after):
            a = np.asarray(im if im is not None else after, dtype=np.uint8)
            if a.ndim == 3 and a.shape[0] in (1, 3) and a.shape[-1] not in (1, 3):
                a = a.transpose(1, 2, 0)
            imgs.append(a)
        both = np.concatenate(imgs, axis=1)
        os.makedirs(AIM_FRAMES_DIR, exist_ok=True)
        Image.fromarray(both).resize((both.shape[1] * 4, both.shape[0] * 4), Image.NEAREST).save(
            os.path.join(AIM_FRAMES_DIR, name))
    except Exception as e:  # debugging aid only; never stop an episode for it
        print(f"[v17] aim frame not saved: {e}", flush=True)


# Heading from Craftium's player_yaw
# ---------------------------------------------------------------------------
def heading_forward(yaw: float):
    rad = math.radians(yaw)
    return -math.sin(rad), math.cos(rad)


# ---------------------------------------------------------------------------
# Env wrapper: fresh maps, reward, observations
# ---------------------------------------------------------------------------
def _fresh_sync_semaphores(port):
    if port is None:
        return
    try:
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        libc.sem_open.restype = ctypes.c_void_p
        libc.sem_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_uint, ctypes.c_uint]
        for ab in "AB":
            name = f"/crft{ab}{int(port)}".encode()
            libc.sem_unlink(name)
            h = libc.sem_open(name, os.O_CREAT, 0o644, 0)
            if h and h != ctypes.c_void_p(-1).value:
                libc.sem_close(ctypes.c_void_p(h))
    except Exception as e:
        print(f"[v17] warning: could not pre-create sync semaphores: {e}", flush=True)


def _set_recv_timeout(fd, seconds):
    if not isinstance(fd, int) or fd < 0:
        return
    try:
        s = socket.socket(fileno=os.dup(fd))
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVTIMEO, struct.pack("ll", int(seconds), 0))
        finally:
            s.close()
    except OSError as e:
        print(f"[v17] warning: could not set the Luanti socket timeout: {e}", flush=True)


class DungeonV15Env(gym.Wrapper):
    PROPRIO_DIM = 6

    def __init__(self, env, args, stages, rank, eval_levels=None):
        super().__init__(env)
        self.args = args
        self.stages = stages
        self.R = MAP_RADIUS
        self.rng = np.random.default_rng(SEED * 1000 + rank)
        self.level_queue = deque()
        self.eval_levels = deque(eval_levels) if eval_levels else None
        self.default_stage = int(args.start_stage)
        self.n_actions = int(env.action_space.n)
        self.proprio_dim = self.PROPRIO_DIM + self.n_actions + 2
        self.last_action = -1
        self.t_new = 0

        side = 2 * self.R + 1
        half_fov = math.radians(FOV_DEG / 2)
        self._ray_ang = np.linspace(-half_fov, half_fov, 61).astype(np.float32)  # ~1.5 deg apart
        self._ray_t = np.arange(0.25, VIEW_RANGE + 1e-6, 0.25, dtype=np.float32)
        v = np.arange(self.R, -self.R - 1, -1, dtype=np.float32)  # row 0 = straight ahead
        u = np.arange(-self.R, self.R + 1, dtype=np.float32)
        self._v, self._u = np.meshgrid(v, u, indexing="ij")

        self.observation_space = gym.spaces.Dict({
            "image": gym.spaces.Box(0, 255, shape=env.observation_space.shape, dtype=np.uint8),
            "grid": gym.spaces.Box(0.0, 1.0, shape=(3, side, side), dtype=np.float32),
            "proprio": gym.spaces.Box(-1.0, 1.0, shape=(self.proprio_dim,), dtype=np.float32),
        })

        uw = self.env.unwrapped
        extra_env = {}
        for kv in getattr(args, "luanti_env", []) or []:
            k, _, v = kv.partition("=")
            extra_env[k] = v
        if extra_env and isinstance(getattr(uw.mt, "proc_env", None), dict):
            uw.mt.proc_env.update(extra_env)
        self._world_dir = os.path.join(uw.mt.run_dir, "worlds", "world")
        self._pristine_dir = self._world_dir + "_v15_pristine"
        if os.path.isdir(self._world_dir) and not os.path.isdir(self._pristine_dir):
            shutil.copytree(self._world_dir, self._pristine_dir)

        self.layout = None
        self._last_img = None
        self._digfix_off = 0  
        _set_recv_timeout(getattr(uw.mt_chann, "sockfd", None), RECV_TIMEOUT_S)

    def push_level(self, stage, seed):
        self.level_queue.append((int(stage), int(seed)))

    def set_default_stage(self, stage):
        self.default_stage = int(stage)

    def requeue_level(self, stage, seed):
        """Eval: replay a held-out map whose episode was cut short by a Luanti crash."""
        if self.eval_levels is not None:
            self.eval_levels.append((int(stage), int(seed)))

    def _next_level(self):
        if self.eval_levels:
            return self.eval_levels.popleft()
        if self.level_queue:
            return self.level_queue.popleft()
        return (self.default_stage, new_training_seed(self.rng))

    def _copy_digfix_log(self, got):
        """Debug (debug_digfix.py --on): copy this episode's [digfix] lines from Luanti's stderr.txt."""
        try:
            path = os.path.join(self.env.unwrapped.mt.run_dir, "stderr.txt")
            if not os.path.exists(path):
                return
            if os.path.getsize(path) < self._digfix_off:
                self._digfix_off = 0
            with open(path, errors="replace") as f:
                f.seek(self._digfix_off)
                data = f.read()
                self._digfix_off = f.tell()
            lines = [l for l in data.splitlines() if "[digfix]" in l]
            if lines:
                os.makedirs(AIM_FRAMES_DIR, exist_ok=True)
                name = f"digfix_map{self.level[1] - HELDOUT_SEED_BASE:03d}_{'GOT' if got else 'miss'}.txt"
                with open(os.path.join(AIM_FRAMES_DIR, name), "a") as f:
                    f.write("\n".join(lines) + "\n")
        except Exception as e:  # debugging aid only
            print(f"[v17] digfix log not copied: {e}", flush=True)

    def _stop_luanti(self, peer_closed=False):
        uw = self.env.unwrapped
        ch = uw.mt_chann
        if ch.is_open():
            if not peer_closed:
                try:
                    ch.send_kill()
                except Exception as e:
                    print(f"[v17] warning: could not send kill to Luanti: {e}", flush=True)
            fd = getattr(ch, "connfd", None)
            if fd is not None:
                if not peer_closed:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                ch.connfd = None
            elif hasattr(ch, "close_conn"): 
                try:
                    ch.close_conn()
                except Exception:
                    pass
        try:
            uw.mt.close_pipes()
        except Exception:
            pass
        proc = getattr(uw.mt, "proc", None)
        if proc is not None:
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                print("[v17] warning: Luanti did not exit after 15 s; killing it", flush=True)
                proc.kill()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
        elif hasattr(uw.mt, "wait_close"):
            uw.mt.wait_close()

    def _restart_with_clean_world(self):
        """Stop Luanti and restore the untouched world so walls/entities from the last map are gone."""
        uw = self.env.unwrapped
        self._stop_luanti()
        _fresh_sync_semaphores(uw.mt.config.get("port"))
        if os.path.isdir(self._pristine_dir):
            shutil.rmtree(self._world_dir, ignore_errors=True)
            shutil.copytree(self._pristine_dir, self._world_dir)

    # -- helpers --
    def _heading(self, info):
        yaw = info.get("player_yaw", None)
        if yaw is None:
            return 1.0, 0.0
        return heading_forward(float(yaw))

    def _xz(self, info):
        pos = info.get("player_pos", None)
        if pos is None:
            return None, None
        return float(pos[0]), float(pos[2])

    def _ego(self, grid2d, x, z, fx, fz):
        rx, rz = fz, -fx 
        wx = x + self._v * fx + self._u * rx
        wz = z + self._v * fz + self._u * rz
        rows = np.rint(wz).astype(np.int32)
        cols = np.rint(wx).astype(np.int32)
        out = np.zeros(rows.shape, dtype=np.float32)
        ok = (rows >= 0) & (rows < grid2d.shape[0]) & (cols >= 0) & (cols < grid2d.shape[1])
        out[ok] = grid2d[rows[ok], cols[ok]]
        return out

    def _obs(self, img, info, pitch_deg):
        side = 2 * self.R + 1
        x, z = self._xz(info)
        fx, fz = self._heading(info)
        if x is not None:
            grid = np.stack([self._ego(m, x, z, fx, fz) for m in (self.seen_wall_map, self.seen_map, self.visited)])
        else:
            grid = np.zeros((3, side, side), np.float32)
        max_steps = max(self.env.unwrapped.max_timesteps or 1, 1)
        proprio = np.array([
            np.clip(self.hp_est / 10.0 - 1.0, -1, 1),  # HP estimate from damage rewards
            np.clip(pitch_deg / MAX_DOWN_DEG, -1, 1),  # measured pitch, + = looking down
            np.clip(self.recent_damage, 0, 1),
            np.clip(2.0 * self.t / max_steps - 1.0, -1, 1),
            np.clip(self.n_visited / 200.0 * 2 - 1, -1, 1),
            1.0 if self.recent_kill > 0 else -1.0,
        ], dtype=np.float32)
        
        prev = -np.ones(self.n_actions, np.float32)
        if self.last_action >= 0:
            prev[self.last_action] = 1.0
        stall = np.clip((self.t - self.t_new) / 50.0 * 2 - 1, -1, 1)  # steps since a new block, full at 100
        here = np.clip(np.log1p(self.cell_visits) / np.log1p(50) * 2 - 1, -1, 1)
        proprio = np.concatenate([proprio, prev, [stall, here]]).astype(np.float32)
        return {
            "image": np.asarray(img, dtype=np.uint8),
            "grid": grid,
            "proprio": proprio,
        }

    # -- gym API --
    def reset(self, **kwargs):
        stage, seed = self._next_level()
        name, max_steps, mapgen_kwargs = self.stages[stage]
        ascii_map = generate_map(seed, mapgen_kwargs, max_monsters=self.args.max_monsters)
        self.layout = DungeonLayout(ascii_map)
        self.level = (stage, seed)

        options = {"minetest_conf": {"ascii_map": ascii_map.replace("\n", "\\n")}}
        for attempt in range(5):
            self._restart_with_clean_world()
            self.env.unwrapped.max_timesteps = max_steps
            try:
                obs, info = self.env.reset(options=options)
                break
            except Exception as e:  
                if attempt == 4:
                    raise
                print(f"[v17] Luanti failed to start ({e}); retrying", flush=True)
                self._stop_luanti(peer_closed="closed by peer" in str(e))
                time.sleep(2.0 * (attempt + 1))
        _set_recv_timeout(getattr(self.env.unwrapped.mt_chann, "connfd", None), RECV_TIMEOUT_S)
        self._last_img = obs

        self.visited = np.zeros(self.layout.walkable.shape, dtype=np.float32)
        self.seen_map = np.zeros(self.layout.walkable.shape, dtype=np.float32)  # blocks the camera has seen
        self.seen_wall_map = np.zeros(self.layout.walkable.shape, dtype=np.float32)
        self.visit_count = np.zeros(self.layout.walkable.shape, dtype=np.int32)  # NGU count mode
        self.n_visited = 0
        self.cell_visits = 1
        self.t = 0
        self.t_new = 0
        self.last_action = -1
        self.recent_damage = 0.0
        self.recent_kill = 0
        self.kills = 0
        self.hp_est = 20.0
        self.damage_events = 0
        self.near_steps = 0      # logging only: steps within punching distance of the diamond
        self.near_punches = 0    # punches made while there
        self.first_near = -1
        
        self.close_punches = 0   # from under 1 block (horizontal) of the diamond's centre
        self.capped_punches = 0  # looking down at the cap (pitch >= MAX_DOWN_DEG)
        self.aimed_2x = 0        # ray meets the stock 2x box
        self.aimed_35x = 0       # ray meets the 3.5x-tall box
        self.punch_pitch = []    # pitch of each near punch (median reported)
        self.punch_dist = []     # horizontal distance of each near punch (median reported)
        self.prev_info = info
        x, z = self._xz(info)
        self.start_dist = self.layout.spawn_dist
        d0 = self.layout.maze_distance(x, z) if x is not None else None
        self.min_dist = d0 if d0 is not None else self.start_dist  # logging only
        if x is not None:
            self._visit(x, z)
            self._reveal(x, z, *self._heading(info), float(info.get("pitch_deg", 0.0)))
        return self._obs(obs, info, float(info.get("pitch_deg", 0.0))), info

    def _reveal(self, x, z, fx, fz, pitch_deg):
        """Mark the blocks inside the camera's view cone, stopping each ray at the first wall."""
        rng = VIEW_RANGE
    
        top = pitch_deg - 45.5
        if top > 0:
            rng = min(rng, 1.625 / math.tan(math.radians(top)) + 1.0)
        base = math.atan2(fz, fx)
        ang = base + self._ray_ang
        t = self._ray_t[self._ray_t <= rng]
        if len(t) == 0:
            return
        px = x + np.cos(ang)[:, None] * t[None, :]
        pz = z + np.sin(ang)[:, None] * t[None, :]
        rows = np.rint(pz).astype(np.int32)
        cols = np.rint(px).astype(np.int32)
        blk = self.layout.sample_blocked(rows, cols) > 0.5  # outside the map counts as wall
        hit = np.cumsum(blk, axis=1)
        keep = (hit == 0) | ((hit == 1) & blk)  # everything up to and including the first wall
        inside = (rows >= 0) & (rows < self.seen_map.shape[0]) & (cols >= 0) & (cols < self.seen_map.shape[1])
        m = keep & inside
        r, c = rows[m], cols[m]
        self.seen_map[r, c] = 1.0
        self.seen_wall_map[r, c] = self.layout.blocked[r, c]
        r0, c0 = self.layout.world_to_rc(x, z)
        if 0 <= r0 < self.seen_map.shape[0] and 0 <= c0 < self.seen_map.shape[1]:
            self.seen_map[r0, c0] = 1.0

    def _visit(self, x, z):
        r, c = self.layout.world_to_rc(x, z)
        if 0 <= r < self.visited.shape[0] and 0 <= c < self.visited.shape[1]:
            self.visit_count[r, c] += 1
            self.cell_visits = int(self.visit_count[r, c])
        if 0 <= r < self.visited.shape[0] and 0 <= c < self.visited.shape[1] and self.visited[r, c] == 0:
            self.visited[r, c] = 1.0
            self.n_visited += 1
            return True
        return False

    def step(self, action):
        crashed = False
        try:
            obs, reward, terminated, truncated, info = self.env.step(action)
        except (ConnectionError, OSError) as e:
            crashed = True
            print(f"[v17] Luanti stopped responding at step {self.t} ({e}); restarting it", flush=True)
            self._stop_luanti(peer_closed="closed by peer" in str(e))
            obs, reward, terminated, truncated = self._last_img, 0.0, False, True
            info = {k: v for k, v in self.prev_info.items() if k != "episode_stats"}
        prev_img = getattr(self, "_last_img", None)
        self._last_img = obs
        self.t += 1
        self.last_action = int(np.asarray(action).reshape(-1)[0])
        raw = float(reward)
        got = raw >= 5.0
        killed = 0.25 <= raw < 5.0  # Craftium's own +0.5 per kill 
        damaged = raw < -1e-6

        shaped = raw + STEP_PENALTY
        if killed:
            self.kills += 1
            self.recent_kill = 12
        else:
            self.recent_kill = max(0, self.recent_kill - 1)
        if damaged:
            self.damage_events += 1
            self.hp_est = max(0.0, self.hp_est - (-raw) / abs(DAMAGE_REWARD))
            self.recent_damage = min(1.0, self.recent_damage + 0.5)
        else:
            self.recent_damage *= 0.9

        x, z = self._xz(info)
        if x is not None:
            if self._visit(x, z):  # visited grid for the observation
                self.t_new = self.t
            self._reveal(x, z, *self._heading(info), float(info.get("pitch_deg", 0.0)))
            d = self.layout.maze_distance(x, z)  # logging only (min_dist/progress)
            if d is not None:
                self.min_dist = min(self.min_dist, d)
            # Logging only: is the agent within punching distance of the diamond?
            gr, gc = self.layout.goal_rc
            hd = math.hypot(x - gc, z - gr)
            if d is not None and d <= 4 and hd <= 3.6:
                self.near_steps += 1
                if self.last_action == 3:
                    self.near_punches += 1
                    pitch = float(info.get("pitch_deg", 0.0))
                    fx, fz = self._heading(info)
                    py = float(info["player_pos"][1])
                    self.close_punches += int(hd < 1.0)
                    self.capped_punches += int(pitch >= MAX_DOWN_DEG)
                    self.aimed_2x += int(punch_hits_diamond(x, py, z, fx, fz, pitch, gc, gr, DIAMOND_HALF))
                    aimed = punch_hits_diamond(x, py, z, fx, fz, pitch, gc, gr, DIAMOND_HALF * 1.75)
                    self.aimed_35x += int(aimed)
                    if aimed and AIM_FRAMES_DIR:
                        save_aim_frames(prev_img, obs, f"map{self.level[1] - HELDOUT_SEED_BASE:03d}_t{self.t:04d}_"
                                        f"d{hd:.1f}_p{pitch:.0f}_{'GOT' if got else 'miss'}.png")
                    self.punch_pitch.append(pitch)
                    self.punch_dist.append(hd)
                if self.first_near < 0:
                    self.first_near = self.t

        if terminated and not got:
            shaped += DEATH_PENALTY

        self.prev_info = info
        info["cell_visits"] = self.cell_visits  # steps spent in the current cell this episode
        if (terminated or truncated) and AIM_FRAMES_DIR:
            self._copy_digfix_log(got)
        if terminated or truncated:
            info["episode_stats"] = dict(
                stage=self.level[0], seed=self.level[1],
                success=int(got), died=int(terminated and not got), kills=self.kills,
                damage_events=self.damage_events, steps=self.t, cells=self.n_visited,
                start_dist=self.start_dist, min_dist=self.min_dist, near_steps=self.near_steps,
                near_punches=self.near_punches, first_near=self.first_near,
                close_punches=self.close_punches, capped_punches=self.capped_punches,
                aimed_2x=self.aimed_2x, aimed_35x=self.aimed_35x,
                punch_pitch_med=float(np.median(self.punch_pitch)) if self.punch_pitch else None,
                punch_dist_med=float(np.median(self.punch_dist)) if self.punch_dist else None,
                progress=float(1.0 - self.min_dist / max(self.start_dist, 1)),
                monsters=self.layout.n_monsters, crashed=int(crashed),
            )
        pitch = float(info.get("pitch_deg", 0.0))
        if truncated and not terminated and not crashed:
            terminated, truncated = True, False
        return self._obs(obs, info, pitch), shaped, terminated, truncated, info


# ---------------------------------------------------------------------------
# Feature extractor
# ---------------------------------------------------------------------------
class ResidualBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.block = nn.Sequential(nn.ReLU(), nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(), nn.Conv2d(ch, ch, 3, padding=1))

    def forward(self, x):
        return x + self.block(x)


class ImpalaBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)
        self.pool = nn.MaxPool2d(3, stride=2, padding=1)
        self.res1, self.res2 = ResidualBlock(cout), ResidualBlock(cout)

    def forward(self, x):
        return self.res2(self.res1(self.pool(self.conv(x))))


class ImpalaCNN(nn.Module):
    def __init__(self, in_ch, out_dim=256):
        super().__init__()
        self.net = nn.Sequential(ImpalaBlock(in_ch, 16), ImpalaBlock(16, 32), ImpalaBlock(32, 32), nn.ReLU(), nn.Flatten())
        with torch.no_grad():
            n = self.net(torch.zeros(1, in_ch, 64, 64)).shape[1]
        self.linear = nn.Sequential(nn.Linear(n, out_dim), nn.ReLU())
        self.out_dim = out_dim

    def forward(self, x):
        return self.linear(self.net(x))


class DungeonV15Extractor(BaseFeaturesExtractor):

    def __init__(self, observation_space: gym.spaces.Dict, cnn_dim=256, grid_dim=128, proprio_dim=32):
        super().__init__(observation_space, features_dim=cnn_dim + grid_dim + proprio_dim)
        img_shape = observation_space.spaces["image"].shape  # (C, H, W) after VecTransposeImage
        self.cnn = ImpalaCNN(img_shape[0], cnn_dim)
        g = observation_space.spaces["grid"].shape
        self.grid_net = nn.Sequential(
            nn.Conv2d(g[0], 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(), nn.Flatten(),
        )
        with torch.no_grad():
            n = self.grid_net(torch.zeros(1, *g)).shape[1]
        self.grid_fc = nn.Sequential(nn.Linear(n, grid_dim), nn.ReLU())
        p = observation_space.spaces["proprio"].shape[0]
        self.proprio_net = nn.Sequential(nn.Linear(p, proprio_dim), nn.ReLU())
        self.norm = nn.LayerNorm(cnn_dim + grid_dim + proprio_dim)

    def forward(self, obs):
        return self.norm(torch.cat([
            self.cnn(obs["image"]),
            self.grid_fc(self.grid_net(obs["grid"].float())),
            self.proprio_net(obs["proprio"].float()),
        ], dim=1))


# ---------------------------------------------------------------------------
# Env construction
# ---------------------------------------------------------------------------
def make_env(args, rank, stages, eval_levels=None):
    def _init():
        time.sleep(rank * 1.0)
        np.random.seed(SEED * 1000 + rank)
        stage = eval_levels[0][0] if eval_levels else args.start_stage
        boot_map = generate_map(12345 + rank, stages[stage][2])
        # Sync mode: the server waits for the client every frame, so the world is paused while PPO trains
        conf = {"rwd_damage": DAMAGE_REWARD, "dedicated_server_step": SERVER_STEP}
        env = craftium.make_dungeon_env(
            boot_map,
            frameskip=FRAMESKIP,
            rgb_observations=True,
            soft_reset=False,
            max_timesteps=stages[stage][1],
            fps_max=FPS_MAX,
            init_frames=INIT_FRAMES,
            minetest_conf=conf,
            sync_mode=True,
        )
        env = DungeonEightActions(env, mouse_mov=MOUSE_MOV, max_down_deg=MAX_DOWN_DEG, max_up_deg=MAX_UP_DEG)
        env = DungeonV15Env(env, args, stages, rank, eval_levels=eval_levels)
        return env

    return _init


def build_vec_env(args, stages, eval_levels_per_env=None):
    fns = [
        make_env(args, i, stages, eval_levels=(eval_levels_per_env[i] if eval_levels_per_env else None))
        for i in range(args.num_envs)
    ]
    envs = SubprocVecEnv(fns, start_method="spawn")
    return VecMonitor(envs)


_PREEXISTING_RUN_DIRS = None  # luanti-run-* dirs that existed before this run started


def _luanti_users():
    """Map each luanti-run-* dir in the current folder -> PIDs whose working dir is inside it."""
    here = os.path.abspath(".")
    users = {}
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            cwd = os.readlink(f"/proc/{pid}/cwd")
        except OSError:
            continue
        rel = os.path.relpath(cwd, here)
        top = rel.split(os.sep)[0]
        if top.startswith("luanti-run-"):
            users.setdefault(top, []).append(int(pid))
    return users


def _kill(pids, sig):
    for pid in pids:
        try:
            os.kill(pid, sig)
        except OSError:
            pass


def cleanup_luanti(startup=False):
    """Stop this run's Luanti processes and delete leftover luanti-run-* folders.
    Folders still used by a live Luanti from another run """
    import signal
    global _PREEXISTING_RUN_DIRS
    dirs = set(glob.glob("luanti-run-*"))
    if startup:
        _PREEXISTING_RUN_DIRS = dirs
    else:
        time.sleep(1.0)
        ours = dirs - (_PREEXISTING_RUN_DIRS or set())
        users = _luanti_users()
        pids = [pid for d in ours for pid in users.get(d, [])]
        if pids:
            _kill(pids, signal.SIGTERM)
            time.sleep(2.0)
            _kill(pids, signal.SIGKILL)
    users = _luanti_users()
    removed = 0
    for d in dirs:
        if d not in users:
            shutil.rmtree(d, ignore_errors=True)
            removed += 1
    if startup and removed:
        print(f"** Removed {removed} stale luanti-run-* folders from earlier runs")


def _install_exit_cleanup():
    import atexit
    import signal

    def _raise(signum, frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            signal.signal(sig, _raise)
        except (ValueError, OSError):
            pass
    atexit.register(cleanup_luanti)


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------
def _mem_available_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return float("nan")


def _swap_used_gb():
    try:
        vals = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                vals[k] = int(v.split()[0])
        return (vals.get("SwapTotal", 0) - vals.get("SwapFree", 0)) / 1e6
    except (OSError, ValueError):
        return float("nan")


class TimingCallback(BaseCallback):
    """Logs seconds spent collecting vs training per iteration, and pure env steps/s."""

    def __init__(self):
        super().__init__()
        self.t_rollout_start = None
        self.t_rollout_end = None

    def _on_rollout_start(self):
        now = time.time()
        if self.t_rollout_end is not None:
            self.logger.record("time/train_seconds", now - self.t_rollout_end)
        self.t_rollout_start = now

    def _on_rollout_end(self):
        self.t_rollout_end = time.time()
        dt = self.t_rollout_end - self.t_rollout_start
        n = self.model.n_steps * self.model.n_envs
        self.logger.record("time/collect_seconds", dt)
        self.logger.record("time/env_steps_per_sec", n / max(dt, 1e-6))
        # Memory pressure diagnostics (a sudden jump in train_seconds usually means swap or GPU memory spill)
        self.logger.record("sys/mem_available_gb", _mem_available_gb())
        self.logger.record("sys/swap_used_gb", _swap_used_gb())
        if torch.cuda.is_available():
            self.logger.record("sys/cuda_mem_reserved_gb", torch.cuda.memory_reserved() / 1e9)
            free, total = torch.cuda.mem_get_info()
            self.logger.record("sys/gpu_free_gb", free / 1e9)

    def _on_step(self):
        return True


class V17Callback(BaseCallback):
    def __init__(self, args, stages, csv_path, state_path, lr_state):
        super().__init__()
        self.args = args
        self.stages = stages
        self.csv_path = csv_path
        self.state_path = state_path
        self.lr_state = lr_state
        self.rng = np.random.default_rng(SEED + 7)
        self.curriculum = Curriculum(stages, promote_success=PROMOTE_SUCCESS, window=PROMOTE_WINDOW,
                                     min_episodes=PROMOTE_WINDOW, easier_frac=EASIER_FRAC,
                                     start_stage=args.start_stage,
                                     promote_success_monsters=PROMOTE_SUCCESS_MONSTERS)
        w = WINDOW
        self.succ = deque(maxlen=w)
        self.succ_target_new = deque(maxlen=w)
        self.kills = deque(maxlen=w)
        self.progress = deque(maxlen=w)
        self.died = deque(maxlen=w)
        self.timeout = deque(maxlen=w)
        self.death_after_pause = deque(maxlen=w)
        self.total_diamonds = 0
        self.crashed_total = 0
        self.f = None
        self.t = 0
        self._low_v = 0

    # -- level assignment --
    def _assign(self, env_idx):
        stage = self.curriculum.pick_stage(self.rng)
        self.training_env.env_method("push_level", stage, new_training_seed(self.rng), indices=[env_idx])

    def _on_training_start(self):
        near = os.path.join(os.path.dirname(self.csv_path), "near_diamond.csv")
        new = not os.path.exists(near)
        self.f_near = open(near, "a")
        if new:
            self.f_near.write("timestep,stage,seed,success,died,steps,first_near,near_steps,near_punches\n")
        # Map seeds depend on the step count, so a resumed run doesn't replay the maps of its first hours
        self.rng = np.random.default_rng([SEED + 7, int(self.num_timesteps)])
        exists = os.path.exists(self.csv_path) and os.path.getsize(self.csv_path) > 0
        self.f = open(self.csv_path, "a")
        if not exists:
            self.f.write("timestep,stage,seed,success,died,kills,damage_events,steps,cells,"
                         "start_dist,min_dist,progress,monsters,crashed\n")
        self.training_env.env_method("set_default_stage", self.curriculum.stage)
        for i in range(self.training_env.num_envs):
            self._assign(i)

    def _on_rollout_start(self):
        self.t = 0

    def _on_step(self):
        infos = self.locals["infos"]
        dones = self.locals["dones"]
        self.t += 1

        for i, info in enumerate(infos):
            if not dones[i] or "episode_stats" not in info:
                continue
            s = info["episode_stats"]
            self.f.write(f"{self.num_timesteps},{s['stage']},{s['seed']},{s['success']},"
                         f"{s['died']},{s['kills']},{s['damage_events']},{s['steps']},{s['cells']},"
                         f"{s['start_dist']},{s['min_dist']},{s['progress']:.3f},{s['monsters']},{s['crashed']}\n")
            self.f_near.write(f"{self.num_timesteps},{s['stage']},{s['seed']},{s['success']},{s['died']},"
                              f"{s['steps']},{s['first_near']},{s['near_steps']},{s['near_punches']}\n")
            if s["crashed"]:
                self.crashed_total += 1
                self._assign(i)
                continue  
            if s["success"]:
                self.total_diamonds += 1
            if s["stage"] == self.curriculum.stage:
                self.succ.append(s["success"])
                self.kills.append(s["kills"])
                self.progress.append(s["progress"])
                self.died.append(s["died"])
                self.timeout.append(int(not s["success"] and not s["died"]))
            if s["died"]:
                self.death_after_pause.append(int(self.t <= 1))
            if s["stage"] == len(self.stages) - 1:
                self.succ_target_new.append(s["success"])

            if self.curriculum.record(s["stage"], bool(s["success"])):
                st = self.curriculum.stage
                print(f"\n** [{self.num_timesteps:,}] Promoted to stage {st}: {self.stages[st][0]}\n", flush=True)
                self.training_env.env_method("set_default_stage", st)
                self.succ.clear(); self.kills.clear(); self.progress.clear(); self.died.clear(); self.timeout.clear()
                if self.curriculum.is_final and self.lr_state.get("final_from") is None:
                    self.lr_state["final_from"] = self.num_timesteps
            self._assign(i)
        return True

    def _network_health(self):
        rb = self.model.rollout_buffer
        vstd = float(np.std(rb.values))
        self.logger.record("diag/value_std", vstd)
        self.logger.record("diag/return_std", float(np.std(rb.returns)))
        try:
            obs = {k: v.reshape(-1, *v.shape[2:]) for k, v in rb.observations.items()}
            idx = np.random.choice(next(iter(obs.values())).shape[0], size=256, replace=False)
            pol = self.model.policy
            with torch.no_grad():
                t = {k: torch.as_tensor(v[idx], device=pol.device) for k, v in obs.items()}
                f = pol.extract_features(t)
                f = f[0] if isinstance(f, tuple) else f
                raw = pol.features_extractor
                pre = torch.cat([raw.cnn(t["image"].float() / 255.0),
                                 raw.grid_fc(raw.grid_net(t["grid"].float())),
                                 raw.proprio_net(t["proprio"].float())], dim=1)
            self.logger.record("diag/feature_std", float(f.std(0).mean()))
            self.logger.record("diag/raw_feature_dead_frac", float((pre.abs().max(0).values == 0).float().mean()))
        except Exception as e:  # diagnostics must never stop training
            self.logger.record("diag/error", str(e)[:80])
        self._low_v = self._low_v + 1 if vstd < 1e-4 else 0
        if self._low_v == 10:
            print("** WARNING: the value prediction has been the same for every state for 10 updates "
                  "(diag/value_std ~0). The network is not learning from its inputs; stop and tell me.", flush=True)

    def _on_rollout_end(self):
        L = self.logger
        self._network_health()
        L.record("curriculum/stage", self.curriculum.stage)
        L.record("curriculum/stage_rolling_success", self.curriculum.rolling_success())
        L.record("curriculum/promote_at", self.curriculum.threshold())
        L.record("custom/total_diamonds", self.total_diamonds)
        L.record("custom/luanti_crashes", self.crashed_total)
        if self.succ:
            L.record("custom/success_rate", float(np.mean(self.succ)))
            L.record("custom/kills_mean", float(np.mean(self.kills)))
            L.record("custom/progress_mean", float(np.mean(self.progress)))
            L.record("custom/death_rate", float(np.mean(self.died)))
            L.record("custom/timeout_rate", float(np.mean(self.timeout)))
        if self.succ_target_new:
            # Every training map is fresh in v17, so this is success on unseen final-stage maps
            L.record("custom/success_target_unseen", float(np.mean(self.succ_target_new)))
        if self.death_after_pause:
            L.record("custom/death_after_pause_frac", float(np.mean(self.death_after_pause)))
        env = self.training_env
        while env is not None:
            if hasattr(env, "pop_stats"):
                for k, v in env.pop_stats().items():
                    L.record(f"intrinsic/{k}", v)
                break
            env = getattr(env, "venv", None)
        if self.f:
            self.f.flush()
            self.f_near.flush()
        if self.n_calls % (CHECKPOINT_EVERY // max(self.training_env.num_envs, 1)) < self.model.n_steps:
            self._save_state()

    def _save_state(self):
        state = {"timesteps": int(self.num_timesteps), "stage": self.curriculum.stage,
                 "stage_name": self.stages[self.curriculum.stage][0],
                 "lr_final_from": self.lr_state.get("final_from")}
        with open(self.state_path, "w") as f:
            json.dump(state, f)

    def _on_training_end(self):
        self._save_state()
        if self.f:
            self.f.close()
            self.f_near.close()


def _find_ngu(env):
    while env is not None:
        if hasattr(env, "save") and hasattr(env, "pop_stats"):
            return env
        env = getattr(env, "venv", None)
    return None


class NGUCheckpointCallback(BaseCallback):
    """Saves the NGU networks next to each ppo_<steps>_steps.zip as ngu_<steps>_steps.pt."""

    def __init__(self, ngu, save_freq, save_path):
        super().__init__()
        self.ngu, self.save_freq, self.save_path = ngu, save_freq, save_path

    def _on_step(self):
        if self.n_calls % self.save_freq == 0:
            self.ngu.save(os.path.join(self.save_path, f"ngu_{self.num_timesteps}_steps.pt"))
        return True


def module_for_checkpoint(path):
    import importlib
    import io
    import sys
    import zipfile
    try:
        with zipfile.ZipFile(path) as zf:
            st = torch.load(io.BytesIO(zf.read("policy.pth")), map_location="cpu")
        w = st.get("features_extractor.grid_net.0.weight")
        if w is not None and int(w.shape[1]) == 2:
            print(f"** {path} is a v17.2 checkpoint (full wall grid): using Proc_Dungeon_train_v17_2.py", flush=True)
            return importlib.import_module("Proc_Dungeon_train_v17_2")
    except Exception as e:
        print(f"** could not inspect {path} ({e}); assuming v17.3", flush=True)
    return sys.modules[__name__]


def make_lr_schedule(args, lr_state):
    total = args.total_timesteps

    def schedule(progress_remaining):
        start = lr_state.get("final_from")
        if start is None:
            return args.lr
        end = lr_state.get("end") or total
        done = (1.0 - progress_remaining) * end
        frac = min(max((done - start) / max(end - start, 1), 0.0), 1.0)
        return max(args.lr * (1.0 - frac), args.min_lr)

    return schedule


# ---------------------------------------------------------------------------
# Evaluation on held-out maps
# ---------------------------------------------------------------------------
def evaluate(args, stages):
    n = args.eval_episodes
    seeds = [HELDOUT_SEED_BASE + i for i in range(n)]
    per_env = [[(args.eval_stage, s) for s in seeds[i::args.num_envs]] for i in range(args.num_envs)]
    envs = build_vec_env(args, stages, eval_levels_per_env=per_env)
    model = PPO.load(args.eval, env=envs, device="cuda" if torch.cuda.is_available() else "cpu")

    results = {}
    obs = envs.reset()
    while len(results) < n:
        actions, _ = model.predict(obs, deterministic=args.eval_deterministic)
        obs, _, dones, infos = envs.step(actions)
        for i, (d, info) in enumerate(zip(dones, infos)):
            if d and "episode_stats" in info:
                s = info["episode_stats"]
                if s.get("crashed"):
                    if s["seed"] in seeds and s["seed"] not in results:  # spare-env fallback maps aren't replayed
                        print(f"[eval] map {s['seed'] - HELDOUT_SEED_BASE}: Luanti crashed; replaying it", flush=True)
                        envs.env_method("requeue_level", s["stage"], s["seed"], indices=[i])
                    continue
                if s["seed"] in seeds and s["seed"] not in results:
                    results[s["seed"]] = s
                    print(f"[eval] map {s['seed'] - HELDOUT_SEED_BASE:3d}: "
                          f"success={s['success']} died={s['died']} kills={s['kills']} "
                          f"progress={s['progress']:.2f} steps={s['steps']}", flush=True)
    envs.close()
    cleanup_luanti()
    succ = np.mean([r["success"] for r in results.values()])
    print(f"\n** Held-out success on {n} unseen maps ({stages[args.eval_stage][0]}, "
          f"deterministic={args.eval_deterministic}): {succ:.1%}")
    # v17.3f: where the near-diamond punches were aimed, wins vs timeouts
    for name, keep in (("wins", lambda r: r["success"]), ("timeouts", lambda r: not r["success"] and not r["died"])):
        rs = [r for r in results.values() if keep(r)]
        tot = {k: sum(r.get(k, 0) for r in rs) for k in
               ("near_punches", "aimed_2x", "aimed_35x", "close_punches", "capped_punches")}
        pp = [r["punch_pitch_med"] for r in rs if r.get("punch_pitch_med") is not None]
        pd_ = [r["punch_dist_med"] for r in rs if r.get("punch_dist_med") is not None]
        print(f"** {name} ({len(rs)}): near punches {tot['near_punches']}, ray on 2x box {tot['aimed_2x']}, "
              f"on 3.5x box {tot['aimed_35x']}, from <1 block {tot['close_punches']}, at look-down cap "
              f"{tot['capped_punches']}; median pitch {np.median(pp) if pp else float('nan'):.1f} deg, "
              f"median distance {np.median(pd_) if pd_ else float('nan'):.2f} blocks")
    tag = "" if args.eval_stage == len(DEFAULT_STAGES) - 1 else f"_{stages[args.eval_stage][0]}"
    if args.max_monsters != 3:
        tag += f"_cap{args.max_monsters if args.max_monsters >= 0 else 'none'}"
    out = os.path.splitext(args.eval)[0] + f"_eval_{'det' if args.eval_deterministic else 'stoch'}{tag}.json"
    with open(out, "w") as f:
        json.dump({"success_rate": float(succ), "episodes": list(results.values())}, f, indent=1)
    print(f"** Saved per-map results to {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def _check_damage_patch():
    """Without patch_craftium_damage.py the damage reward and the HP estimate are silently 0/20."""
    try:
        import patch_craftium_damage as pcd
        path = pcd.find_init_lua()
        src = open(path).read()
        if pcd.MARKER not in src:
            print(f"\n** WARNING: {path} is not damage-patched, so the damage reward does nothing and the HP "
                  f"input stays at full. Run: python patch_craftium_damage.py\n", flush=True)
        hb = getattr(pcd, "HITBOX_MARKER", None)
        print(f"** Diamond hitbox: {'3.5x (v17.3e patch)' if hb and hb in src else 'stock 2x'}", flush=True)
        if pcd.DIG_MARKER not in src:
            print(f"\n** WARNING: {path} lacks the v17.3d dig fix, so punches aimed through the diamond after "
                  f"a punch on the floor do nothing. Run: python patch_craftium_damage.py\n", flush=True)
        if getattr(pcd, "REACT_MARKER", "-") not in src:
            print(f"\n** WARNING: {path} lacks the v17.3g reactivation fix: if the agent walks ~32 blocks away and "
                  f"comes back, the diamond is a plain item that gives no reward. Run: python patch_craftium_damage.py\n",
                  flush=True)
    except Exception as e:
        print(f"** Could not check the damage patch ({e})", flush=True)


def main(args=None):
    args = args or parse_args()
    stages = DEFAULT_STAGES
    _check_damage_patch()
    cleanup_luanti(startup=True)
    _install_exit_cleanup()

    if args.eval:
        evaluate(args, EVAL_STAGES)
        return

    log_path = os.path.join(RUNS_DIR, args.run_name)
    ckpt_dir = os.path.join(log_path, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    print(f"** Storing run data in {log_path}")
    print("** Stages: " + " -> ".join(s[0] for s in stages))
    new_logger = logger.configure(log_path, ["stdout", "csv", "tensorboard"])
    print("** Grid: walls the camera has seen + seen blocks + own trail (13x13); 16 status inputs incl. "
          f"previous action and stuck counters; {int(MOUSE_MOV * 32)} px (~{int(MOUSE_MOV * 32) * 1.122:.1f} deg) per "
          f"look step; look down to ~{MAX_DOWN_DEG:g} deg")

    lr_state = {"final_from": None}
    if args.resume and args.start_stage == 0:
        # This run's own state first; for a resume under a NEW --run-name, the state of the run the
        # checkpoint came from (next to final_model.zip, or one level up from checkpoints/).
        rdir = os.path.dirname(os.path.abspath(args.resume))
        cands = [os.path.join(d, "curriculum_state.json") for d in (log_path, rdir, os.path.dirname(rdir))]
        state_file = next((c for c in cands if os.path.exists(c)), None)
        if state_file:
            with open(state_file) as f:
                args.start_stage = stage_index_from_state(json.load(f), stages)
            print(f"** Resuming curriculum at stage {args.start_stage} ({stages[args.start_stage][0]}) "
                  f"from {state_file}")
        else:
            print("** WARNING: resuming but no curriculum_state.json found; starting at stage 0", flush=True)
    if args.start_stage >= len(stages) - 1:
        lr_state["final_from"] = 0  # fresh run; on resume this becomes the resume timestep (below)

    envs = build_vec_env(args, stages)
    from ngu import NGUReward
    if args.ngu_penalty:
        envs = ngu = NGUReward(envs, beta=NGU_PENALTY_BETA, penalty=True)
        print(f"** Intrinsic reward: NGU as a repeat penalty (beta={NGU_PENALTY_BETA}, never positive)")
    else:
        envs = ngu = NGUReward(envs, beta=NGU_BETA)
        print(f"** Intrinsic reward: NGU (beta={NGU_BETA}, episodic count x RND, centred)")
    if args.resume:
        p = os.path.join(os.path.dirname(args.resume),
                         os.path.basename(args.resume).replace("ppo_", "ngu_", 1).replace(".zip", ".pt"))
        if not os.path.exists(p) or p == args.resume:
            p = os.path.splitext(args.resume)[0] + "_ngu.pt"  # final_model.zip -> final_model_ngu.pt
        if os.path.exists(p) and p != args.resume:
            ngu.load(p)
            print(f"** Restored NGU networks from {p}")
        else:
            print("** No saved NGU networks next to the checkpoint; NGU restarts from scratch")
    print(f"** Rewards: diamond +10, kill +0.5 (Craftium), damage {DAMAGE_REWARD}/HP, "
          f"death {DEATH_PENALTY}, step {STEP_PENALTY}; no maze-distance reward")
    print(f"** Luanti sync mode on, {SERVER_STEP} s per frame")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"** PyTorch device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
    try:
        if args.resume:
            model = PPO.load(args.resume, env=envs, device=device,
                                      custom_objects={"learning_rate": make_lr_schedule(args, lr_state),
                                                      "lr_schedule": make_lr_schedule(args, lr_state),
                                                      "ent_coef": args.ent_coef,
                                                      "gamma": GAMMA,
                                                      "gae_lambda": GAE_LAMBDA,
                                                      "n_epochs": N_EPOCHS,
                                                      "batch_size": BATCH_SIZE})
            lr_state["end"] = model.num_timesteps + args.total_timesteps
            if lr_state["final_from"] is not None:
                lr_state["final_from"] = model.num_timesteps  # decay over the resumed segment
            print(f"** Resumed at {model.num_timesteps:,} steps: ent_coef={model.ent_coef}, gamma={model.gamma}, "
                  f"lr={args.lr}->{args.min_lr} over the next {args.total_timesteps:,} steps"
                  if lr_state["final_from"] is not None else
                  f"** Resumed at {model.num_timesteps:,} steps: ent_coef={model.ent_coef}, gamma={model.gamma}")
        else:
            model = PPO(
                "MultiInputPolicy",
                envs,
                n_steps=N_STEPS,
                batch_size=BATCH_SIZE,
                n_epochs=N_EPOCHS,
                learning_rate=make_lr_schedule(args, lr_state),
                gamma=GAMMA,
                gae_lambda=GAE_LAMBDA,
                ent_coef=args.ent_coef,
                max_grad_norm=0.5,
                policy_kwargs=dict(
                    features_extractor_class=DungeonV15Extractor,
                    net_arch=dict(pi=[256, 64, 64], vf=[256, 64, 64]),
                    activation_fn=nn.ReLU,
                ),
                seed=SEED,
                device=device,
                verbose=1,
            )
        model.set_logger(new_logger)

        callbacks = [
            CheckpointCallback(save_freq=max(CHECKPOINT_EVERY // args.num_envs, 1),
                               save_path=ckpt_dir, name_prefix="ppo"),
            V17Callback(args, stages, os.path.join(log_path, "episodes.csv"),
                        os.path.join(log_path, "curriculum_state.json"), lr_state),
            TimingCallback(),
        ]
        callbacks.append(NGUCheckpointCallback(ngu, max(CHECKPOINT_EVERY // args.num_envs, 1), ckpt_dir))
        model.learn(total_timesteps=args.total_timesteps, callback=callbacks,
                    reset_num_timesteps=args.resume is None)
        model.save(os.path.join(log_path, "final_model"))
        ngu.save(os.path.join(log_path, "final_model_ngu.pt"))
        print(f"** Finished training. Saved final_model to {log_path}")
    finally:
        envs.close()
        cleanup_luanti()


if __name__ == "__main__":
    main()
