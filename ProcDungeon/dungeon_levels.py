"""
Level utilities for ProcDungeon v17.

- generate_map:     deterministic map from a seed (does not disturb the global numpy RNG)
- DungeonLayout:    parses the ASCII map into a walkable grid, finds spawn/diamond cells,
                    and precomputes maze (BFS) distance to the diamond (v17: logging only)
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

        # Wall map (v17: what the camera can reveal): 1 = blocked or outside the dungeon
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

SAND_ONLY = {"a": 1.0, "b": 0.0, "c": 0.0, "d": 0.0}

DEFAULT_STAGES = [
    # name,               max_steps, mapgen kwargs
    # v17 (no maze-distance reward): a short first stage so a sparse-reward agent finds the diamond
    # by exploring. 2 small rooms, diamond 9-14 blocks from spawn (median 13 over 40 seeds).
    ("s0a_2rooms_nav", 400, dict(n_rooms=2, room_min_size=5, room_max_size=6, dispersion=0.2,
                                 min_monsters_per_room=0, max_monsters_per_room=0)),
    ("s0_3rooms_nav", 1000, dict(n_rooms=3, room_min_size=5, room_max_size=9, dispersion=0.4,
                                 min_monsters_per_room=0, max_monsters_per_room=0)),
    ("s2_3rooms_1a", 1200, dict(n_rooms=3, room_min_size=5, room_max_size=9, dispersion=0.4,
                                min_monsters_per_room=1, max_monsters_per_room=1,
                                monsters=SAND_ONLY)),
    ("s3_5rooms_0-1a", 2000, dict(n_rooms=5, room_min_size=5, room_max_size=9, dispersion=0.4,
                                  min_monsters_per_room=0, max_monsters_per_room=2,
                                  monsters=SAND_ONLY)),
    
    # max_monsters_per_room=2 -> 0 or 1 per room (randint excludes max); total capped by --max-monsters.
    ("s4_8rooms_final", 2800, dict(n_rooms=8, room_min_size=5, room_max_size=10, dispersion=0.4,
                                   min_monsters_per_room=0, max_monsters_per_room=2,
                                   monsters=SAND_ONLY)),
]

# Harder held-out tests (eval only, never trained on; 2026-12-20). Same room sizes (5-10) and sand monster
# as the final stage, but more rooms and dispersion 3.0 (rooms spread out, longer corridors) so the
# diamond is farther: median maze path over the 50 held-out seeds 173 / 205 / 231 / 239 cells (the
# benchmark: 58). Step limits keep the benchmark's ~48 steps per median path cell (2800 / 58).
# Pick one with --eval-stage 5..8; the monster cap still comes from --max-monsters (-1 = no cap).
EVAL_ONLY_STAGES = [
    ("e5_12rooms_far", 8500, dict(n_rooms=12, room_min_size=5, room_max_size=10, dispersion=3.0,
                                  min_monsters_per_room=0, max_monsters_per_room=2, monsters=SAND_ONLY)),
    ("e6_16rooms_far", 10000, dict(n_rooms=16, room_min_size=5, room_max_size=10, dispersion=3.0,
                                   min_monsters_per_room=0, max_monsters_per_room=2, monsters=SAND_ONLY)),
    # 0-2 sand monsters per room (randint excludes max)
    ("e7_18rooms_far_more_monsters", 11000, dict(n_rooms=18, room_min_size=5, room_max_size=10, dispersion=3.0,
                                                 min_monsters_per_room=0, max_monsters_per_room=3,
                                                 monsters=SAND_ONLY)),
    ("e8_20rooms_far_more_monsters", 11500, dict(n_rooms=20, room_min_size=5, room_max_size=10, dispersion=3.0,
                                                 min_monsters_per_room=0, max_monsters_per_room=3,
                                                 monsters=SAND_ONLY)),
]
EVAL_STAGES = DEFAULT_STAGES + EVAL_ONLY_STAGES

def stage_index_from_state(state: dict, stages=None) -> int:
    """Stage index to resume at, from a saved curriculum_state.json."""
    stages = stages or DEFAULT_STAGES
    names = [s[0] for s in stages]
    name = state.get("stage_name")
    if name in names:
        return names.index(name)
    return min(int(state.get("stage", 0)), len(stages) - 1)


class Curriculum:
    def __init__(self, stages, promote_success=0.6, window=200, min_episodes=200,
                 easier_frac=0.25, start_stage=0, promote_success_monsters=None):
        self.stages = stages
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
# Map seeds
# ---------------------------------------------------------------------------
# Map seeds: training draws fresh seeds below this; held-out eval seeds start here and are never trained on.
HELDOUT_SEED_BASE = 900_000_000


def new_training_seed(rng: np.random.Generator) -> int:
    return int(rng.integers(0, HELDOUT_SEED_BASE))
