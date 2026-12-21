"""
Level utilities for ProcDungeon v15.

- generate_map:     deterministic map from a seed (does not disturb the global numpy RNG)
- DungeonLayout:    parses the ASCII map into a walkable grid, finds spawn/diamond cells,
                    and precomputes maze (BFS) distance to the diamond for reward shaping
- LevelSampler:     Prioritized Level Replay (Jiang et al., 2021, arXiv:2010.03934),
                    one buffer per curriculum stage
- Curriculum:       success-gated stage ladder with replay of easier stages

Coordinate convention (from craftium-envs/procgen-dungeons/mods/craftium_env/init.lua):
the ASCII column index is world x and the row index inside a layer is world z.
Layer 0 is the floor, layer 1 holds walls ('#'), the player ('@'), the diamond ('O')
and monsters ('a'..'d').
"""

from collections import deque

import numpy as np


# ---------------------------------------------------------------------------
# Map generation and parsing
# ---------------------------------------------------------------------------
def cap_monsters(ascii_map: str, max_monsters: int, seed: int) -> str:
    """Keep at most `max_monsters` monsters (chosen deterministically from `seed`); the rest become floor."""
    lines = ascii_map.split("\n")
    spots = [(i, j) for i, line in enumerate(lines) for j, ch in enumerate(line) if ch in "abcd"]
    if len(spots) <= max_monsters:
        return ascii_map
    rng = np.random.default_rng(int(seed) + 7_777_777)
    keep = set(map(tuple, (spots[k] for k in rng.choice(len(spots), size=max_monsters, replace=False))))
    for i, j in spots:
        if (i, j) not in keep:
            lines[i] = lines[i][:j] + " " + lines[i][j + 1:]
    return "\n".join(lines)


def generate_map(seed: int, mapgen_kwargs: dict, wall_height: int = 5, max_monsters: int = None,
                 max_tries: int = 20) -> str:
    """Generate an ASCII dungeon for `seed` without touching the caller's global RNG.
    `max_monsters` caps the total monster count for the whole map (None = no cap).
    RandomMapGen occasionally drops a monster on the player or diamond cell (mostly with
    monsters_in_player_spawn=True); such maps are regenerated from a derived seed, so the
    result is still a deterministic function of `seed`."""
    from craftium.extra.random_map_generator import RandomMapGen

    for attempt in range(max_tries):
        state = np.random.get_state()
        np.random.seed((int(seed) + attempt * 1_000_003) % (2 ** 32))
        try:
            gen = RandomMapGen(**mapgen_kwargs)
            ascii_map = gen.rasterize(wall_height=wall_height)
        finally:
            np.random.set_state(state)
        if "@" in ascii_map and "O" in ascii_map:
            break
    else:
        raise ValueError(f"Could not generate a map with '@' and 'O' for seed {seed}")
    if max_monsters is not None and max_monsters >= 0:
        ascii_map = cap_monsters(ascii_map, max_monsters, seed)
    return ascii_map


def _split_layers(ascii_map: str):
    layers, cur = [], []
    for line in ascii_map.split("\n"):
        if line == "-":
            layers.append(cur)
            cur = []
        elif line != "":
            cur.append(line)
    if cur:
        layers.append(cur)
    out = []
    for rows in layers:
        width = max(len(r) for r in rows)
        out.append(np.array([list(r.ljust(width)) for r in rows]))
    return out


class DungeonLayout:
    UNREACHABLE = 10_000

    def __init__(self, ascii_map: str):
        layers = _split_layers(ascii_map)
        floor = layers[0] == "#"
        l1 = layers[1]
        h = min(floor.shape[0], l1.shape[0])
        w = min(floor.shape[1], l1.shape[1])
        floor, l1 = floor[:h, :w], l1[:h, :w]

        self.walkable = floor & (l1 != "#")
        self.height, self.width = self.walkable.shape

        spawn = np.argwhere(l1 == "@")
        goal = np.argwhere(l1 == "O")
        if len(spawn) == 0 or len(goal) == 0:
            raise ValueError("Map has no '@' or 'O' in layer 1")
        self.spawn_rc = tuple(int(v) for v in spawn[0])  # (row=z, col=x)
        self.goal_rc = tuple(int(v) for v in goal[0])
        self.n_monsters = int(np.isin(l1, list("abcd")).sum())

        self.dist = self._bfs(self.goal_rc)
        self.spawn_dist = int(self.dist[self.spawn_rc])

        # Wall map for egocentric observations / aux targets: 1 = blocked or outside the dungeon
        self.blocked = (~self.walkable).astype(np.float32)

    def _bfs(self, start):
        dist = np.full(self.walkable.shape, self.UNREACHABLE, dtype=np.int32)
        dist[start] = 0
        q = deque([start])
        while q:
            r, c = q.popleft()
            d = dist[r, c] + 1
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if (
                    0 <= nr < self.height
                    and 0 <= nc < self.width
                    and self.walkable[nr, nc]
                    and dist[nr, nc] > d
                ):
                    dist[nr, nc] = d
                    q.append((nr, nc))
        return dist

    def world_to_rc(self, x: float, z: float):
        return int(round(z)), int(round(x))

    def maze_distance(self, x: float, z: float):
        """Maze distance (in blocks) from world position to the diamond, or None if unknown."""
        r, c = self.world_to_rc(x, z)
        if 0 <= r < self.height and 0 <= c < self.width and self.dist[r, c] < self.UNREACHABLE:
            return int(self.dist[r, c])
        # Standing on a wall-adjacent rounding boundary: use the best neighbouring cell
        best = None
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r + dr, c + dc
                if 0 <= rr < self.height and 0 <= cc < self.width:
                    d = int(self.dist[rr, cc])
                    if d < self.UNREACHABLE and (best is None or d + 1 < best):
                        best = d + 1
        return best

    def sample_blocked(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Blocked value at integer (row, col) arrays; outside the map counts as blocked."""
        out = np.ones(rows.shape, dtype=np.float32)
        valid = (rows >= 0) & (rows < self.height) & (cols >= 0) & (cols < self.width)
        out[valid] = self.blocked[rows[valid], cols[valid]]
        return out


# ---------------------------------------------------------------------------
# Curriculum
# ---------------------------------------------------------------------------
# NOTE on RandomMapGen monster counts: it draws np.random.randint(min, max), which EXCLUDES
# max. So max_monsters_per_room=1 (v14 stage 2) always gave 0 monsters, and
# max_monsters_per_room=2 (v14 stage 3) gives 0 or 1 per room. To get exactly k monsters
# per room set min = max = k (RandomMapGen special-cases equal values).
ALL_MONSTERS = {"a": 0.4, "b": 0.3, "c": 0.2, "d": 0.1}
# Only the sand monster (Craftium's default monster_type_a = mobs_monster:sand_monster) spawns,
# in every stage and in eval, so results are comparable across runs.
SAND_ONLY = {"a": 1.0, "b": 0.0, "c": 0.0, "d": 0.0}

DEFAULT_STAGES = [
    # name,               max_steps, mapgen kwargs
    ("s0_3rooms_nav", 1000, dict(n_rooms=3, room_min_size=5, room_max_size=9, dispersion=0.4,
                                 min_monsters_per_room=0, max_monsters_per_room=0)),
    # Combat practice: 2 small rooms, one monster in the spawn room and one guarding the diamond.
    # The diamond is ~14 cells away, so episodes are short and most of the reward signal is about
    # hitting monsters / not getting hit. Also replayed during later stages (--arena-frac).
    ("s1_arena_combat", 600, dict(n_rooms=2, room_min_size=6, room_max_size=8, dispersion=0.4,
                                  min_monsters_per_room=1, max_monsters_per_room=1,
                                  monsters_in_player_spawn=True, monsters=SAND_ONLY)),
    ("s2_3rooms_1a", 1200, dict(n_rooms=3, room_min_size=5, room_max_size=9, dispersion=0.4,
                                min_monsters_per_room=1, max_monsters_per_room=1,
                                monsters=SAND_ONLY)),
    ("s3_5rooms_0-1a", 2000, dict(n_rooms=5, room_min_size=5, room_max_size=9, dispersion=0.4,
                                  min_monsters_per_room=0, max_monsters_per_room=2,
                                  monsters=SAND_ONLY)),
    # Final / target stage (the 30% benchmark): 8 rooms.
    # max_monsters_per_room=2 -> 0 or 1 per room (randint excludes max); total capped by --max-monsters.
    ("s4_8rooms_final", 2800, dict(n_rooms=8, room_min_size=5, room_max_size=10, dispersion=0.4,
                                   min_monsters_per_room=0, max_monsters_per_room=2,
                                   monsters=SAND_ONLY)),
]
ARENA_STAGE = 1

# Stage list before the arena was added (curriculum_state.json files without "stage_name"
# store an index into this list). Maps old index -> current stage name.
LEGACY_STAGE_NAMES = ["s0_3rooms_nav", "s2_3rooms_1a", "s3_5rooms_0-1a", "s3_5rooms_0-1a",
                      "s4_8rooms_final", "s4_8rooms_final"]
# Stage names used by earlier v15.2 builds -> current names.
STAGE_ALIASES = {"s3_5rooms_0-1ab": "s3_5rooms_0-1a", "s4_5rooms_1all": "s3_5rooms_0-1a",
                 "s5_8rooms_final": "s4_8rooms_final"}


def stage_index_from_state(state: dict, stages=None) -> int:
    """Stage index to resume at, from a saved curriculum_state.json (handles old files)."""
    stages = stages or DEFAULT_STAGES
    names = [s[0] for s in stages]
    name = state.get("stage_name")
    name = STAGE_ALIASES.get(name, name)
    if name in names:
        return names.index(name)
    old = int(state.get("stage", 0))
    name = LEGACY_STAGE_NAMES[min(old, len(LEGACY_STAGE_NAMES) - 1)]
    return names.index(name)


class Curriculum:
    def __init__(self, stages, promote_success=0.6, window=200, min_episodes=200,
                 easier_frac=0.25, start_stage=0, promote_success_monsters=None,
                 arena_stage=None, arena_frac=0.0):
        self.stages = stages
        self.arena_stage = arena_stage
        self.arena_frac = float(arena_frac)
        self.promote_success = float(promote_success)
        self.promote_success_monsters = (float(promote_success_monsters)
                                         if promote_success_monsters is not None else self.promote_success)
        self.window = int(window)
        self.min_episodes = int(min_episodes)
        self.easier_frac = float(easier_frac)
        self.stage = int(start_stage)
        self.results = deque(maxlen=self.window)
        self.episodes_in_stage = 0

    @property
    def n_stages(self):
        return len(self.stages)

    def threshold(self, stage=None):
        kw = self.stages[self.stage if stage is None else stage][2]
        has_monsters = max(kw.get("max_monsters_per_room", 0), kw.get("min_monsters_per_room", 0)) > 0
        return self.promote_success_monsters if has_monsters else self.promote_success

    @property
    def is_final(self):
        return self.stage >= self.n_stages - 1

    def pick_stage(self, rng: np.random.Generator) -> int:
        # Keep practising combat after the arena stage has been passed.
        if (self.arena_stage is not None and self.stage > self.arena_stage
                and rng.random() < self.arena_frac):
            return int(self.arena_stage)
        if self.stage > 0 and rng.random() < self.easier_frac:
            return int(rng.integers(0, self.stage))
        return self.stage

    def record(self, stage: int, success: bool) -> bool:
        """Record an episode; returns True if this caused a promotion."""
        if stage != self.stage:
            return False
        self.results.append(float(success))
        self.episodes_in_stage += 1
        if (
            not self.is_final
            and self.episodes_in_stage >= self.min_episodes
            and len(self.results) >= self.window
            and np.mean(self.results) >= self.threshold()
        ):
            self.stage += 1
            self.results.clear()
            self.episodes_in_stage = 0
            return True
        return False

    def rolling_success(self):
        return float(np.mean(self.results)) if self.results else 0.0


# ---------------------------------------------------------------------------
# Prioritized Level Replay
# ---------------------------------------------------------------------------
class LevelSampler:
    """
    PLR with rank prioritisation + staleness (Jiang et al., 2021).
    Levels are (stage, seed) pairs; each stage keeps its own buffer.
    Score = mean |GAE advantage| over the steps played on that level (the paper's L1 value loss).
    """

    HELDOUT_SEED_BASE = 900_000_000  # eval seeds live above this and are never sampled for training

    def __init__(self, replay_prob=0.5, buffer_size=500, temperature=0.1, staleness_coef=0.1,
                 min_buffer=32, score_ema=0.5, seed=0):
        self.replay_prob = float(replay_prob)
        self.buffer_size = int(buffer_size)
        self.temperature = float(temperature)
        self.staleness_coef = float(staleness_coef)
        self.min_buffer = int(min_buffer)
        self.score_ema = float(score_ema)
        self.rng = np.random.default_rng(seed)
        self.buffers = {}  # stage -> {seed: {"score": float, "last": int}}
        self.n_sampled = 0

    def _buf(self, stage):
        return self.buffers.setdefault(int(stage), {})

    def new_seed(self):
        return int(self.rng.integers(0, self.HELDOUT_SEED_BASE))

    def sample(self, stage: int):
        """Returns (seed, replayed)."""
        self.n_sampled += 1
        buf = self._buf(stage)
        if len(buf) >= self.min_buffer and self.rng.random() < self.replay_prob:
            seeds = list(buf.keys())
            scores = np.array([buf[s]["score"] for s in seeds], dtype=np.float64)
            last = np.array([buf[s]["last"] for s in seeds], dtype=np.float64)

            ranks = np.empty(len(scores))
            ranks[np.argsort(-scores)] = np.arange(1, len(scores) + 1)
            w = (1.0 / ranks) ** (1.0 / self.temperature)
            p_score = w / w.sum()

            stale = self.n_sampled - last
            p_stale = stale / stale.sum() if stale.sum() > 0 else np.full(len(seeds), 1.0 / len(seeds))

            p = (1 - self.staleness_coef) * p_score + self.staleness_coef * p_stale
            idx = int(self.rng.choice(len(seeds), p=p / p.sum()))
            buf[seeds[idx]]["last"] = self.n_sampled
            return int(seeds[idx]), True
        return self.new_seed(), False

    def update_score(self, stage: int, seed: int, score: float):
        buf = self._buf(stage)
        if seed in buf:
            old = buf[seed]["score"]
            buf[seed]["score"] = self.score_ema * old + (1 - self.score_ema) * float(score)
            return
        buf[seed] = {"score": float(score), "last": self.n_sampled}
        if len(buf) > self.buffer_size:
            worst = min(buf, key=lambda s: buf[s]["score"])
            del buf[worst]

    def state_dict(self):
        return {
            "buffers": {str(k): {str(s): v for s, v in b.items()} for k, b in self.buffers.items()},
            "n_sampled": self.n_sampled,
        }
