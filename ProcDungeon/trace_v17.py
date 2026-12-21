"""
Top-down paths and critic values for a trained v17 agent

Maps: held-out benchmark maps by number (--maps 0,3,25 = seeds 900000000+0,3,25), or training-range
maps with --train-maps
--stage picks the curriculum stage (default: final 8-room stage); smaller stages show easy maps.

"""
import json
import os
import sys

import numpy as np
import torch
from stable_baselines3 import PPO

import Proc_Dungeon_train_v17 as v17
from dungeon_levels import DEFAULT_STAGES, HELDOUT_SEED_BASE, DungeonLayout, generate_map, _split_layers

TRAIN_SEED_BASE = 731_000_000  # outside the held-out range; arbitrary but fixed so runs are repeatable


def parse_range(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def parse_args():
    p = v17.build_parser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--maps", default="0,1,2,3,25", help="Held-out map numbers, e.g. 0,3,25 or 0-9")
    p.add_argument("--train-maps", type=int, default=0, help="Instead of --maps: this many training-range maps")
    p.add_argument("--stage", type=int, default=len(DEFAULT_STAGES) - 1)
    p.add_argument("--out-dir", default="./traces")
    p.add_argument("--tag", default=None, help="Name prefix for the files (default: checkpoint name)")
    p.add_argument("--obs-every", type=int, default=5, help="Keep every Nth observation for the state bank")
    p.set_defaults(num_envs=1)
    return p.parse_args()


def obs_slice(obs, i):
    return {k: np.array(v[i]) for k, v in obs.items()}


def plot_episode(path_png, layout, ascii_map, ep, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    fig = plt.figure(figsize=(6.4, 6.4))
    ax = fig.add_axes([0.04, 0.28, 0.92, 0.64])
    axv = fig.add_axes([0.10, 0.07, 0.84, 0.15])
    ax.imshow(np.where(layout.walkable, 1, 0), cmap=ListedColormap(["#3a3f47", "#f4f4f2"]),
              interpolation="nearest")
    l1 = _split_layers(ascii_map)[1][:layout.height, :layout.width]
    mr, mc = np.where(np.isin(l1, list("abcd")))
    ax.scatter(mc, mr, s=50, marker="X", color="#d64545", edgecolor="white", lw=0.6, zorder=4,
               label="monster (start)")
    x, z = ep["x"], ep["z"]
    t = np.arange(len(x))
    ax.plot(x, z, color="#257de0", lw=0.6, alpha=0.35, zorder=2)
    sc = ax.scatter(x, z, c=t, cmap="viridis", s=4, zorder=3)
    ax.scatter([layout.spawn_rc[1]], [layout.spawn_rc[0]], s=80, color="#2e9e48", edgecolor="white",
               lw=1.2, zorder=5, label="spawn")
    ax.scatter([layout.goal_rc[1]], [layout.goal_rc[0]], s=110, marker="D", color="#f2a600",
               edgecolor="black", lw=0.8, zorder=5, label="diamond")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=9); ax.set_anchor("C")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.005), ncol=3, fontsize=7.5, frameon=False)
    cb = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.01); cb.set_label("step", fontsize=8)
    axv.plot(t, ep["value"], color="#6a4ce2", lw=1)
    axv.set_xlabel("step", fontsize=8); axv.set_ylabel("critic V(s)", fontsize=8)
    ax2 = axv.twinx(); ax2.plot(t, ep["maze_dist"], color="#9a9a9a", lw=1)
    ax2.set_ylabel("maze dist.", fontsize=8, color="#666666")
    axv.tick_params(labelsize=7); ax2.tick_params(labelsize=7)
    fig.savefig(path_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    stage = args.stage
    stage_name, _, mapgen_kwargs = DEFAULT_STAGES[stage]
    if args.train_maps > 0:
        seeds = [TRAIN_SEED_BASE + i for i in range(args.train_maps)]
        kind = "train"
    else:
        seeds = [HELDOUT_SEED_BASE + m for m in parse_range(args.maps)]
        kind = "heldout"
    tag = args.tag or os.path.splitext(os.path.basename(args.ckpt))[0]
    out_dir = os.path.join(args.out_dir, "paths")
    os.makedirs(out_dir, exist_ok=True)

    v17.cleanup_luanti(startup=True)
    v17._install_exit_cleanup()
    n_env = min(args.num_envs, len(seeds))
    args.num_envs = n_env
    per_env = [[(stage, s) for s in seeds[i::n_env]] for i in range(n_env)]
    envs = v17.build_vec_env(args, DEFAULT_STAGES, eval_levels_per_env=per_env)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PPO.load(args.ckpt, env=envs, device=device)
    print(f"** {args.ckpt}: {len(seeds)} {kind} maps on stage {stage_name}, deterministic={args.eval_deterministic}")

    done_seeds, summary = set(), []
    # Each env plays its queue in order, so the env's current seed is known.
    queue_pos = [0] * n_env
    bufs = [dict(x=[], z=[], yaw=[], action=[], reward=[], value=[], maze_dist=[], obs=[]) for _ in range(n_env)]
    layouts = {}

    def layout_for(seed):
        if seed not in layouts:
            m = generate_map(seed, mapgen_kwargs, max_monsters=args.max_monsters)
            layouts[seed] = (DungeonLayout(m), m)
        return layouts[seed]

    obs = envs.reset()
    try:
        while len(done_seeds) < len(seeds):
            with torch.no_grad():
                obs_t, _ = model.policy.obs_to_tensor(obs)
                values = model.policy.predict_values(obs_t).cpu().numpy().ravel()
            actions, _ = model.predict(obs, deterministic=args.eval_deterministic)
            prev_obs = obs
            obs, rewards, dones, infos = envs.step(actions)
            for i in range(n_env):
                b = bufs[i]
                q = per_env[i]
                if queue_pos[i] >= len(q):
                    continue  # this env has finished its maps; it keeps playing fallback maps, ignored
                seed = q[queue_pos[i]][1]
                layout, ascii_map = layout_for(seed)
                info = infos[i]
                pos = info.get("player_pos")
                if pos is not None:
                    x, z = float(pos[0]), float(pos[2])
                    b["x"].append(x); b["z"].append(z)
                    md = layout.maze_distance(x, z)
                    b["maze_dist"].append(np.nan if md is None else md)
                else:
                    b["x"].append(np.nan); b["z"].append(np.nan); b["maze_dist"].append(np.nan)
                b["yaw"].append(float(info.get("player_yaw", np.nan)))
                b["action"].append(int(actions[i])); b["reward"].append(float(rewards[i]))
                b["value"].append(float(values[i]))
                if (len(b["value"]) - 1) % args.obs_every == 0:
                    b["obs"].append(obs_slice(prev_obs, i))
                if not dones[i]:
                    continue
                s = info.get("episode_stats", {})
                if s.get("crashed"):
                    print(f"[trace] seed {seed}: Luanti crashed; replaying", flush=True)
                    envs.env_method("requeue_level", stage, seed, indices=[i])
                    q.append((stage, seed))
                    queue_pos[i] += 1
                    bufs[i] = dict(x=[], z=[], yaw=[], action=[], reward=[], value=[], maze_dist=[], obs=[])
                    continue
                queue_pos[i] += 1
                outcome = "won" if s.get("success") else "died" if s.get("died") else "timeout"
                num = seed - (HELDOUT_SEED_BASE if kind == "heldout" else TRAIN_SEED_BASE)
                base = os.path.join(out_dir, f"{tag}_{kind}_{stage_name}_map{num}_{outcome}")
                ep = {k: np.array(v) for k, v in b.items() if k != "obs"}
                # Discounted return actually received from each step, to compare with V(s)
                g, ret = 0.0, np.zeros(len(ep["reward"]))
                for k in range(len(ret) - 1, -1, -1):
                    g = ep["reward"][k] + v17.GAMMA * g
                    ret[k] = g
                ep["mc_return"] = ret
                bank = {f"obs_{k}": np.stack([o[k] for o in b["obs"]]) for k in b["obs"][0]} if b["obs"] else {}
                np.savez_compressed(base + ".npz", seed=seed, stage=stage, **ep, **bank)
                title = (f"{kind} map {num} ({stage_name}): {outcome} after {len(ep['x'])} steps; "
                         f"shortest path {layout.spawn_dist} blocks")
                plot_episode(base + ".png", layout, ascii_map, ep, title)
                summary.append(dict(map=num, kind=kind, seed=seed, outcome=outcome, steps=len(ep["x"]),
                                    start_dist=int(layout.spawn_dist), v0=float(ep["value"][0]),
                                    mc_return0=float(ret[0]), **{k: s.get(k) for k in
                                    ("kills", "near_steps", "near_punches", "first_near", "cells")}))
                print(f"[trace] {kind} map {num}: {outcome}, {len(ep['x'])} steps -> {base}.png", flush=True)
                done_seeds.add(seed)
                bufs[i] = dict(x=[], z=[], yaw=[], action=[], reward=[], value=[], maze_dist=[], obs=[])
    finally:
        envs.close()
        v17.cleanup_luanti()
    with open(os.path.join(args.out_dir, f"trace_summary_{tag}_{kind}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"** Done: {len(summary)} episodes; pictures in {out_dir}")


if __name__ == "__main__":
    main()
