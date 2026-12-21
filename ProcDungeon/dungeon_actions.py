from craftium.wrappers import DiscreteActionWrapper


class DungeonEightActions(DiscreteActionWrapper):
    """
    8 actions; the agent's indices mean:
      0: NOP   1: forward   2: backward   3: dig (punch/attack)
      4: look right   5: look left   6: look DOWN   7: look UP
    """

    def __init__(self, env, mouse_mov=0.35, max_down_deg=60.0, max_up_deg=10.0):
        while isinstance(env, DiscreteActionWrapper):
            env = env.env
        super().__init__(
            env,
            actions=[
                "forward",
                "backward",
                "dig",
                "mouse x+",
                "mouse x-",
                "mouse y+",
                "mouse y-",
            ],
            mouse_mov=mouse_mov,
        )
        self.max_down_deg = float(max_down_deg)
        self.max_up_deg = float(max_up_deg)
        # Base-wrapper indices: 6 = "mouse y+" (looks up in current Craftium), 7 = "mouse y-" (looks down)
        self.down_cmd, self.up_cmd = 7, 6
        self.calibrated = False
        self.deg_per_step = None  # measured on the first look action
        self.fallback_deg = int(mouse_mov * 32) * 1.122  # Craftium sends int(mouse_mov*32) px; 1.122 deg/px measured
        self.pitch = 0.0

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.pitch = float(info.get("player_pitch", 0.0) or 0.0)
        info["pitch_deg"] = self.pitch
        return obs, info

    def step(self, act):
        act = int(act)
        cmd = act
        if act == 6:  # look down
            cmd = 0 if self.pitch >= self.max_down_deg else self.down_cmd
        elif act == 7:  # look up
            cmd = 0 if self.pitch <= -self.max_up_deg else self.up_cmd

        before = self.pitch
        obs, reward, terminated, truncated, info = super().step(cmd)
        now = info.get("player_pitch", None)
        if now is None:  # Craftium without pitch in info (e.g. the test mock): count steps
            if cmd == self.down_cmd and act == 6:
                self.pitch += self.fallback_deg
            elif cmd == self.up_cmd and act == 7:
                self.pitch -= self.fallback_deg
        else:
            now = float(now)
            delta = now - before
            if cmd in (6, 7) and not self.calibrated and abs(delta) > 0.5:
                wanted_down = act == 6
                if (delta > 0) != wanted_down:
                    self.down_cmd, self.up_cmd = self.up_cmd, self.down_cmd
                    print(f"[actions] look up/down were reversed in this Craftium build "
                          f"(pitch moved {delta:+.1f} deg); swapped", flush=True)
                self.deg_per_step = abs(delta)
                self.calibrated = True
            self.pitch = now
        info["pitch_deg"] = self.pitch
        return obs, reward, terminated, truncated, info
