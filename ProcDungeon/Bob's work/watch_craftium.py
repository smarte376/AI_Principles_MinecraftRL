"""
Watch the trained agent on a dungeon made by Craftium's own random generator (monsters off by
default).  Plays a few episodes and saves each one as an animated GIF,
one frame per agent decision, with the chosen action written under the picture.
Also prints what fraction of the time the agent used each action.

  python watch_craftium.py --checkpoint checkpoints/stage5a_craftium2r/final.zip --n-rooms 2 --seed 500000
  python watch_craftium.py --checkpoint ... --n-rooms 3 --seed 500003 --episodes 2

One dungeon per run (the seed picks it); change --seed for another.  The map is saved to
craftium_maps/.  Output goes to ./rollouts/craftium_<rooms>r_<seed>/ep_00.gif, ...
To open the folder in Windows from WSL:   explorer.exe rollouts
"""
import argparse
import os
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO

from craftium_env import CraftiumMapEnv

NAMES = ["forward", "turn right", "turn left", "look down", "look up", "attack"]
SCALE = 3          # enlarge each frame so it is easy to see
BAR = 34           # height of the caption bar in pixels
STACK = 4          # must match training (VecFrameStack(venv, 4))


def load_font(size=16):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()


def captioned(frame, text, color=(255, 255, 255)):
    h, w = frame.shape[:2]
    img = Image.fromarray(frame).resize((w * SCALE, h * SCALE), Image.NEAREST)
    canvas = Image.new("RGB", (img.width, img.height + BAR), (20, 20, 20))
    canvas.paste(img, (0, 0))
    ImageDraw.Draw(canvas).text((8, img.height + 7), text, fill=color, font=FONT)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--obs", type=int, default=128)
    ap.add_argument("--n-rooms", type=int, default=2)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=500_000, help="500000 or more: a dungeon never used in training")
    ap.add_argument("--max-steps", type=int, default=800)
    ap.add_argument("--room-min", type=int, default=7)
    ap.add_argument("--room-max", type=int, default=15)
    ap.add_argument("--monsters-max", type=int, default=0)
    ap.add_argument("--monsters-min", type=int, default=0, help="min monsters per room (none in the start room)")
    ap.add_argument("--monster-types", default="default", help="a, b, c, d (letters) or 'default' (Craftium's mix)")
    ap.add_argument("--kill-reward", type=float, default=0.0)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    global FONT
    FONT = load_font()
    if a.out is None:
        a.out = os.path.join("rollouts", f"craftium_{a.n_rooms}r_{a.seed}")
    os.makedirs(a.out, exist_ok=True)

    # Plain PPO and recurrent (LSTM) models are both accepted: the saved file says which it is.
    import zipfile, io, torch
    with zipfile.ZipFile(a.checkpoint) as z:
        weights = torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu")
    recurrent = any("lstm" in k for k in weights)
    if recurrent:
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO.load(a.checkpoint)
        print("recurrent model (LSTM state is carried between steps and reset at each episode start)")
    else:
        model = PPO.load(a.checkpoint)
    env = CraftiumMapEnv(a.seed, a.n_rooms, obs=a.obs, max_agent_steps=a.max_steps,
                         room_min=a.room_min, room_max=a.room_max, monsters_max=a.monsters_max,
                         monsters_min=a.monsters_min, monster_types=a.monster_types,
                         kill_reward=a.kill_reward, map_dir="craftium_maps", heldout=True)
    c = 3  # colour channels per frame

    for ep in range(a.episodes):
        frame, _ = env.reset()
        # same frame stack as training: older slots start at zero, newest frame goes last
        stack = np.zeros((a.obs, a.obs, c * STACK), dtype=np.uint8)
        stack = np.roll(stack, -c, axis=-1)
        stack[..., -c:] = frame

        frames = [captioned(frame, "start")]
        counts, won, steps = Counter(), False, 0
        lstm_state, episode_start = None, np.ones((1,), dtype=bool)
        while True:
            if recurrent:
                action, lstm_state = model.predict(stack[None], state=lstm_state, episode_start=episode_start,
                                                   deterministic=a.deterministic)
                episode_start = np.zeros((1,), dtype=bool)
            else:
                action, _ = model.predict(stack[None], deterministic=a.deterministic)
            action = int(action[0])
            frame, reward, term, trunc, info = env.step(action)
            steps += 1
            counts[NAMES[action]] += 1
            stack = np.roll(stack, -c, axis=-1)
            stack[..., -c:] = frame
            if reward >= 5:
                won = True
            label = f"step {steps}: {NAMES[action]}"
            if term or trunc:
                label += "   WIN +10" if won else ("   DIED" if info.get("died") else "   (time out)")
                frames.append(captioned(frame, label, (120, 255, 120) if won else (255, 140, 140)))
                break
            frames.append(captioned(frame, label))

        path = os.path.join(a.out, f"ep_{ep:02d}.gif")
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=150, loop=0)
        mix = ", ".join(f"{k} {100 * v // steps}%" for k, v in counts.most_common())
        print(f"ep {ep}: {'WIN ' if won else 'miss'} in {steps} steps -> {path}\n        actions: {mix}")

    env.close()


if __name__ == "__main__":
    main()