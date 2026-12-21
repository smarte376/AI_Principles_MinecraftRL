"""
Environment wrapper for dungeons made by Craftium's own random map generator.

Same behavior as OneRoomEnv (frameskip 4, 5 no-op steps after reset, +10 win flag, our own
step limit), but the dungeon comes from craftium.make_dungeon_env(ascii_map=None, ...).

Craftium has no seed argument for its generator; it uses numpy's global random state. We
save that state, seed it for the map, build the environment, and put the state back, so the
rest of the program is not made deterministic by accident.

A soft reset replays the same dungeon, so with rebuild_every=N the environment is closed and
rebuilt with a NEW dungeon every N episodes.  A rebuild also starts a fresh game process,
which clears that process's memory leak.
"""
import gymnasium as gym
import numpy as np
import craftium

from train_baseline import ACTIONS, OneRoomEnv


class CraftiumMapEnv(OneRoomEnv):
    def __init__(self, seed, n_rooms, obs=128, frameskip=4, max_agent_steps=800,
                 room_min=7, room_max=15, monsters_max=0, rebuild_every=0, map_dir=None, heldout=False,
                 monsters_min=0, monster_types="a", kill_reward=0.0):
        gym.Env.__init__(self)
        self.frameskip, self.max_agent_steps = frameskip, max_agent_steps
        self.n_rooms_spec, self.obs_size = n_rooms, obs     # an int, or a range like "2-4"
        self.n_rooms = None
        self.room_min, self.room_max, self.monsters_max = room_min, room_max, monsters_max
        # Monsters: monsters_min..monsters_max per room (0 and 0 = none; none in the start room).
        # monster_types is a string of letters: "a" = sand_monster only, "ab" = a and b equally likely, ...
        # kill_reward is what Craftium pays for killing a monster (its default is 0.5; we use 0).
        self.monsters_min = min(monsters_min, monsters_max)
        self.monster_types, self.kill_reward = monster_types, kill_reward
        self.rebuild_every, self.map_dir, self.heldout = rebuild_every, map_dir, heldout
        self.base_seed, self.build_count, self.episodes = seed, 0, 0
        self.raw = None
        self._build()
        self.observation_space = gym.spaces.Box(0, 255, (obs, obs, 3), np.uint8)
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self.t = 0

    def _map_seed(self):
        # Training: a different dungeon for every rebuild, spread out so workers do not repeat
        # each other, always below 400000.  Evaluation (heldout=True) uses the seed as given;
        # give it 500000 or more so it can never be a dungeon the agent trained on.
        if self.heldout:
            return self.base_seed
        return (self.base_seed + 7919 * self.build_count) % 400_000

    def _build(self):
        seed = self._map_seed()
        state = np.random.get_state()
        np.random.seed(seed)
        spec = str(self.n_rooms_spec)
        if "-" in spec:                      # e.g. "2-4": the number of rooms is drawn per dungeon
            lo, hi = (int(x) for x in spec.split("-"))
            self.n_rooms = int(np.random.randint(lo, hi + 1))
        else:
            self.n_rooms = int(spec)
        if self.monster_types == "default":     # Craftium's own mix: a 40%, b 30%, c 20%, d 10%
            probs = {"a": 0.4, "b": 0.3, "c": 0.2, "d": 0.1}
        else:                                    # the listed letters, equally likely
            types = [t for t in self.monster_types if t in "abcd"] or ["a"]
            probs = {k: (1.0 / len(types) if k in types else 0.0) for k in "abcd"}
        try:
            # Craftium's make_dungeon_env changes a settings dictionary shared by every environment
            # in this program, so the kill reward is set explicitly every time.
            out = craftium.make_dungeon_env(
                ascii_map=None,
                mapgen_kwargs=dict(n_rooms=self.n_rooms, room_min_size=self.room_min,
                                   room_max_size=self.room_max,
                                   min_monsters_per_room=self.monsters_min,
                                   max_monsters_per_room=self.monsters_max,
                                   monsters=probs),
                wall_height=5, return_map_str=True,
                obs_width=self.obs_size, obs_height=self.obs_size,
                minetest_conf=dict(rwd_kill_monster=float(self.kill_reward)),
            )
        finally:
            np.random.set_state(state)
        self.raw, amap = out if isinstance(out, tuple) else (out, None)
        self.map_seed = seed
        if amap is not None and self.map_dir:
            import os
            os.makedirs(self.map_dir, exist_ok=True)
            layers = amap.split("\n-\n")
            with open(os.path.join(self.map_dir, f"map_{self.n_rooms}r_{seed}.txt"), "w") as f:
                f.write(layers[1] if len(layers) > 1 else amap)
        self.build_count += 1

    def reset(self, seed=None, options=None):
        if self.rebuild_every and self.episodes > 0 and self.episodes % self.rebuild_every == 0:
            try:
                self.raw.close()
            except Exception:
                pass
            self._build()
        self.episodes += 1
        return super().reset(seed=seed, options=options)

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        if term or trunc:
            # winning ends the episode too, so ended-without-winning-and-not-timed-out = the player died
            info["died"] = bool(term and not info.get("is_success", False))
        return obs, r, term, trunc, info