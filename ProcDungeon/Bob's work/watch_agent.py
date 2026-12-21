"""
Watch the trained agent. Plays a few episodes and saves each one as an animated GIF,
one frame per agent decision, with the chosen action written under the picture.
Also prints what fraction of the time the agent used each action.

  python watch_agent.py --checkpoint "$LATEST"
  python watch_agent.py --checkpoint "$LATEST" --dmin 3 --dmax 5     # the harder distance

Output goes to ./rollouts/ep_00.gif, ep_01.gif, ...   Use the same --obs as training.
To open the folder in Windows from WSL:   explorer.exe rollouts
"""
import argparse
import os
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO

from train_baseline import OneRoomEnv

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
    ap.add_argument("--dmin", type=float, default=1.0)
    ap.add_argument("--dmax", type=float, default=1.5)
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--seed", type=int, default=100_000, help="a dungeon the agent has not trained on")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--rooms", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--corridor", type=int, default=2)
    ap.add_argument("--spokes", type=int, default=1)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--out", default="rollouts")
    a = ap.parse_args()

    global FONT
    FONT = load_font()
    os.makedirs(a.out, exist_ok=True)

    model = PPO.load(a.checkpoint)
    env = OneRoomEnv(a.seed, a.dmin, a.dmax, obs=a.obs, max_agent_steps=a.max_steps, rooms=a.rooms,
            corridor=a.corridor, spokes=a.spokes)
    c = 3  # colour channels per frame

    for ep in range(a.episodes):
        frame, _ = env.reset()
        # same frame stack as training: older slots start at zero, newest frame goes last
        stack = np.zeros((a.obs, a.obs, c * STACK), dtype=np.uint8)
        stack = np.roll(stack, -c, axis=-1)
        stack[..., -c:] = frame

        frames = [captioned(frame, "start")]
        counts, won, steps = Counter(), False, 0
        while True:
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
                label += "   WIN +10" if won else "   (time out)"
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
