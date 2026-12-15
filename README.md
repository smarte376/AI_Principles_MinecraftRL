<a id="top"></a>
<div align="center">

# 🕳️ Autonomous Underground Cave / Maze Exploration in a Voxel Simulation

### *Teaching an AI to explore 3D caves using nothing but pixels*

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-API-0081A5)
![Craftium](https://img.shields.io/badge/Env-Craftium%20%2F%20Luanti-6DB33F)
![Algorithm](https://img.shields.io/badge/RL-RecurrentPPO%20(CNN%2BLSTM)-blueviolet)
![Speleo](https://img.shields.io/badge/Speleo--v0-solved%20✓-2ea44f)
![Dungeons](https://img.shields.io/badge/ProcDungeons--v0-in%20progress-orange)

<img src="assets/cover.jpg" width="760" alt="Autonomous Cave Exploration"/>

**Sebastian M · Piyaporn P · Bob G**<br/>
Principles of AI (16:198:530:01) · Instructor: Bernhard Firner · Rutgers University · Fall 2026

<br/>

| ▶️ [Videos](#video) | 📍 [Where We Are](#status) | 🗺️ [Process](#process) | 🎯 [Goals](#s3) | 🧠 [Method](#s7) | 🔦 [Speleo Results](#s8) | 💎 [Dungeon Results](#s9) | 📚 [References](#refs) |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|

</div>

---

<a id="video"></a>
## ▶️ Progress Video

<div align="center">

<!-- Upload the full 7-min progress video to YouTube (unlisted) and replace VIDEO_ID. -->

[![Watch the progress video](https://img.youtube.com/vi/VIDEO_ID/maxresdefault.jpg)](https://www.youtube.com/watch?v=VIDEO_ID)

*Click to watch the 7-minute progress update*

</div>

<a id="agent-videos"></a>
### 🎬 Agent Demo Videos

<div align="center">

<table>
<tr>
<th align="center">🔦 Speleo v3</th>
<th align="center">🔦 Speleo v6 ✅</th>
<th align="center">💎 ProcDungeons v8</th>
</tr>
<tr>
<td align="center">
<a href="https://youtube.com/shorts/wRc9AaIcsj0">
<img src="https://img.youtube.com/vi/wRc9AaIcsj0/hqdefault.jpg" width="260" alt="Speleo v3 agent"/>
</a>
<br/>
<a href="https://youtube.com/shorts/wRc9AaIcsj0"><b>▶️ Watch v3</b></a>
</td>
<td align="center">
<a href="https://youtube.com/shorts/fiq2Kh5G8qU">
<img src="https://img.youtube.com/vi/fiq2Kh5G8qU/hqdefault.jpg" width="260" alt="Speleo v6 agent"/>
</a>
<br/>
<a href="https://youtube.com/shorts/fiq2Kh5G8qU"><b>▶️ Watch v6</b></a>
</td>
<td align="center">
<a href="https://youtu.be/GyYg9zq8Rdg">
<img src="https://img.youtube.com/vi/GyYg9zq8Rdg/hqdefault.jpg" width="260" alt="ProcDungeons v8 agent"/>
</a>
<br/>
<a href="https://youtu.be/GyYg9zq8Rdg"><b>▶️ Watch v8</b></a>
</td>
</tr>
<tr>
<td valign="top">

**Change:** episodes 500 → 2,500 steps<br/>
**Result:** ~94% success, but a **bug drew the torches as big bright blocks**, so the caves were much easier to see. Kept as an accidental "bright landmarks" test.

</td>
<td valign="top">

**Change:** dim caves, `ent_coef` 0.03, **frameskip 2 → 4**<br/>
**Result:** **Solved.** ~88% success in training; **83–93%** on 30 caves it never trained on.

</td>
<td valign="top">

**Change:** +1.0 bonus the first time it sees the diamond, 1.5M-step run<br/>
**Result:** reaches the diamond room and clears its guards, but **just misses hitting the diamond**. Its camera can't look down yet.

</td>
</tr>
</table>

*Click a thumbnail to watch on YouTube.*

</div>

---

<a id="status"></a>
## 📍 Where We Are Now

> **Stage 1 (Speleo) is solved ✅. Stage 2 (ProcDungeons), the stretch goal, is in progress: the agent now wins some episodes 🔄**

```
 ① Proposal   ② Env setup   ③ Speleo-v0      ④ ProcDungeons-v0   ⑤ Final eval    ⑥ Demo + report
 ██████████   ██████████    ██████████       ██████████         ██████████     ██████████
    100%         100%       SOLVED (v6)      v12, wins ~2%      SOLVED (v12)      Done
```

| | Milestone | Status |
|:--:|:--|:--:|
| ① | Project proposal presented (Oct 21, 2026) | ✅ |
| ② | Craftium built headless in Colab (Xvfb), with a saved build on Drive that restores in about 1 minute | ✅ |
| ② | Custom random-cave environment (`envs/random_speleo`): dim caves with floor torches | ✅ |
| ③ | **Speleo-v0 solved:** RecurrentPPO v6, **83% / 93%** success on 30 caves it never trained on | ✅ |
| ④ | ProcDungeons-v0: agent navigates rooms, fights monsters, sometimes collects the diamond (v10–v12) | ✅  |
| ④ | ProcDungeons v13: keep v11's exploration and v12's diamond-collection rate | ✅|
| ⑤ | Curiosity reward (RND / NGU) as a pure-pixel replacement for coordinate-based shaping | ✅ |
| ⑥ | Final demo video + report | ✅ |

> ✅ done · 🔄 in progress · ⬜ planned

<details>
<summary><b>📝 Update log</b> (click to expand)</summary>

| Date | Update |
|:--|:--|
| Oct 21, 2026 | Proposal presented: Craftium + PPO + curiosity |
| Oct 2026 | First Colab notebook: PPO + NGU curiosity. Agent locked into one action early (entropy dropped to near 0) |
| ~Nov 16–17, 2026 | Switched to **RecurrentPPO (CNN + LSTM)** with 8 parallel random caves. Speleo v1–v6 |
| Nov 17, 2026 | **Speleo v6 solved:** 83% (stochastic) / 93% (deterministic) on 30 caves it never trained on |
| ~Nov 18–20, 2026 | ProcDungeons v1–v12: reward shaping, a larger action set, then fine-tuning from saved models |
| Nov 2026 | **First diamond wins** (v10). v11: reaches the diamond room in ~20% of episodes |
| Nov 2026 | v13, plus a final evaluation on dungeons it has never seen |

</details>

---

<a id="process"></a>
## 🗺️ Project Process

```mermaid
flowchart LR
    P1["① Proposal<br/>Oct 21"]:::done --> P2["② Env setup<br/>Craftium + Colab"]:::done
    P2 --> P3["③ Speleo-v0<br/>v1 → v6 ✅"]:::done
    P3 --> P4["④ ProcDungeons-v0<br/>v1 → v12 ✅"]:::done
    P4 --> P5["v13<br/>keep exploring + win more✅"]:::done
    P5 --> P6["⑤ Final eval<br/>dungeons never seen✅"]:::done
    P6 --> P7["🎬 Demo + Report✅"]:::done
    P4 -.-> P8["Optional:<br/>RND / NGU curiosity✅"]:::done

    classDef done fill:#2ea44f,stroke:#1b7f3b,color:#fff
    classDef now  fill:#f9ab00,stroke:#b07800,color:#000
    classDef todo fill:#e1e4e8,stroke:#959da5,color:#24292e
```

<sub>🟩 done · 🟨 in progress now · ⬜ to do</sub>

```mermaid
gantt
    title Project Timeline (Fall 2026)
    dateFormat  YYYY-MM-DD
    axisFormat  %b %d
    section Planning
    Proposal & deck                 :done,   p1, 2026-10-01, 2026-10-21
    section Stage 1
    Colab setup + PPO/NGU attempt   :done,   p2, 2026-10-22, 2026-11-14
    Speleo v1–v6 (RecurrentPPO)     :done,   p3, 2026-11-15, 2026-11-18
    section Stage 2
    ProcDungeons v1–v12             :done, p4, 2026-11-18, 2026-11-22
    ProcDungeons v13+               :        p5, 2026-11-22, 2026-12-01
    section Results
    Final evaluation                :        p6, 2026-12-01, 2026-12-07
    Demo + report                   :done,   p7, 2026-12-07, 2026-12-14
```
<sub>Dates after Nov 21 are our working plan. Adjust them to the course deadlines.</sub>

---

<a id="s1"></a>
## 🟦 Slide 1 / 9 — The Question

<div align="center">
<img src="assets/hero.jpg" width="760" alt="How to teach an AI to explore caves?"/>
</div>

<div align="right"><sub><a href="#s2">Next ▶</a></sub></div>

---

<a id="s2"></a>
## 🟦 Slide 2 / 9 — Problem Difficulty & Prior Work

<div align="center">
<img src="assets/timeline.jpg" width="760" alt="Timeline: 2016 Project Malmo, 2019 MineRL, 2025 Craftium"/>
</div>

| 🧱 The Challenge | 🕰️ Prior Work | 🚀 Our Approach |
|:--|:--|:--|
| Standard RL struggles in 3D visual mazes because of **partial observability** (walls made of identical-looking pixels) and **sparse rewards**. Without an incentive to explore, policies collapse into **local minima**. | **Project Malmo** (Microsoft, 2016) and **MineRL** (CMU, 2019) used Minecraft's voxel sandbox for deep RL and imitation learning, but they are **slow, expensive, and inflexible**. | **Craftium** (ICML 2025), a fast C++ engine built on **Luanti**, avoids those legacy bottlenecks. On top of it we add **curiosity-driven RL**. |

<div align="right"><sub><a href="#s1">◀ Prev</a> · <a href="#s3">Next ▶</a></sub></div>

---

<a id="s3"></a>
## 🎯 Slide 3 / 9 — Project Overview & Core Goals

> ### 🏁 Primary Objective
> Train a **vision-based RL agent** to navigate, explore, and map 3D cave systems in Craftium.

<div align="center">
<img src="assets/goals.jpg" width="640" alt="Stage 1 Speleo-v0, Stage 2 ProcDungeons-v0"/>
</div>

| | Goal | Environment | Difficulty |
|:--:|:--|:--|:--:|
| 🔦 **Stage 1** | Explore a closed procedural cave and reach the **bottom as fast as possible** | `Craftium/Speleo-v0` | ✅ **Solved** (83–93% on caves it never trained on) |
| 💎 **Stage 2** *(stretch)* | Survive a **monster dungeon** and find the goal (e.g., a diamond) | `Craftium/ProcDungeons-v0` | 🔄 **In progress**: first diamond wins (v10–v12) |

**Input:** only `64 × 64 × 3` RGB pixels. The agent gets no map and no coordinates.

<div align="right"><sub><a href="#s2">◀ Prev</a> · <a href="#s4">Next ▶</a></sub></div>

---

<a id="s4"></a>
## 🧩 Slide 4 / 9 — Learned Rules & Emergent Behaviors

> ### 🚫 Zero Hand-Coded Rules
> The agent gets **no** A\* pathfinding, pre-mapped terrain, or programmed navigation heuristics. It learns every behavior **end to end through trial and error**.

<table>
<tr>
<td width="55%" valign="top">

**What the agent has to learn about the environment's physics**

- 🧱 **Collision boundaries:** solid voxel walls block movement
- ⬇️ **3D traversal and gravity:** height, jump timing, and falling on uneven cave floors
- ⌨️ **Action economy:** useful key combinations, such as *jump + forward* to climb a ledge

</td>
<td width="45%" align="center">

<img src="assets/speleo.jpg" width="300" alt="Craftium Speleo-v0 view"/>

<sub>Craftium/Speleo-v0 (source: <a href="https://github.com/mikelma/craftium">Craftium GitHub</a>)</sub>

</td>
</tr>
</table>

<div align="right"><sub><a href="#s3">◀ Prev</a> · <a href="#s5">Next ▶</a></sub></div>

---

<a id="s5"></a>
## ⚡ Slide 5 / 9 — Why Craftium?

<div align="center">
<img src="assets/craftium.jpg" width="640" alt="Legacy Java wrappers vs Craftium C++ engine"/>
</div>

| | Legacy (Malmo / MineRL) | **Craftium** ✅ |
|:--|:--|:--|
| Engine | Java-heavy Minecraft wrappers | **Luanti** (C++ voxel engine) |
| Speed | Slow | **> 2,000 steps/sec** |
| Setup | Complex local installs | Runs in **Google Colab** |
| API | Custom | **Gymnasium**-compatible, customizable environments |
| Simulator | — | Ready-made, so we don't have to build one |

<div align="right"><sub><a href="#s4">◀ Prev</a> · <a href="#s6">Next ▶</a></sub></div>

---

<a id="s6"></a>
## ⚙️ Slide 6 / 9 — Environment Setup

<div align="center">
<img src="assets/env_setup.jpg" width="780" alt="Observation, Actions, Headless Run"/>
</div>

<table>
<tr>
<th>👁️ Observation</th><th>🎮 Actions: <code>Discrete(7)</code></th><th>🖥️ Headless Run</th>
</tr>
<tr>
<td valign="top">

`64 × 64 × 3` RGB pixels only<br/>
Last **4 frames stacked**<br/>
No map, no coordinates

</td>
<td valign="top">

| Key | Action |
|:--:|:--|
| `–` | no-op |
| `W` | forward |
| `SPC` | jump |
| `◀ ▶` | camera x− / x+ |
| `▲ ▼` | camera y− / y+ |

*jump + forward = climb a ledge*

</td>
<td valign="top">

```
Colab + GPU  → runs training
     ↓
Xvfb         → virtual display
     ↓
RecordVideo  → watch the agent
```

No physical screen needed

</td>
</tr>
</table>

> **Actions used in the trained agents:** Speleo uses **5** (do nothing, forward, jump, look right, look left). ProcDungeons grew from 5 to **8** (adding backward, sword/`dig`, look up and look down).

<div align="right"><sub><a href="#s5">◀ Prev</a> · <a href="#s7">Next ▶</a></sub></div>

---

<a id="s7"></a>
## 🧠 Slide 7 / 9 — Machine Learning Methodology

> ### 🔁 How the Agent Learns
> The agent is **not** programmed with a pathfinding algorithm. It learns a policy by trial and error inside Craftium, using only **what it sees** (pixels) and **the rewards it gets**.

<div align="center">
<img src="assets/learning_loop.jpg" width="680" alt="Learning loop diagram"/>
</div>

#### 🔄 What changed after the proposal

The proposal planned **PPO + a CNN over 4 stacked frames + a curiosity bonus**. In our first notebook, that agent locked into one action early (entropy fell to almost 0, and reward stayed around −2,800), the same exploration problem as setting ε too small in Monte Carlo control. We switched to a **recurrent** agent that remembers what it has already seen:

```mermaid
flowchart LR
    A["🖼️ One 64×64 RGB frame"] --> B["🧠 CNN encoder<br/>3 conv layers → 512-d"]
    B --> C["🎭 Actor LSTM<br/>256 units"]
    B --> D["📏 Critic LSTM<br/>256 units"]
    C --> E["🎮 Action<br/>5 Speleo / 8 Dungeon"]
    D --> F["V(s)"]
    E --> G["🌍 Craftium<br/>8 parallel worlds"]
    G -->|shaped reward| H["🔧 RecurrentPPO update"]
    F --> H
    H --> B
```

| | Proposal | **Built** |
|:--|:--|:--|
| Algorithm | PPO, `CnnPolicy` | **RecurrentPPO, `CnnLstmPolicy`** (sb3-contrib) |
| Memory | Stack of 4 frames | **Separate LSTMs for the actor and the critic** (256 units each), so it remembers turns and dead ends that are no longer in view |
| Parallel worlds | 1 | **8**, each with its own randomly generated cave or dungeon |
| Rollout / batch | — | `n_steps=512`, `batch_size=1024`, `n_epochs=4` |
| Exploration | Curiosity bonus (RND/NGU) | **Reward shaping** + entropy bonus (`ent_coef`). Curiosity is now an optional experiment |

<div align="right"><sub><a href="#s6">◀ Prev</a> · <a href="#s8">Next ▶</a></sub></div>

---

<a id="s8"></a>
## 🔦 Slide 8 / 9 — Stage 1 Results: Speleo-v0 ✅

**Task:** start at y ≈ 5 and get to the bottom of a dim, randomly generated cave. **Success** = getting below y = −35 (the floor is at y = −45).

**Reward (`DeltaDepthWrapper`):** **+5 × each new deepest point** reached, **−0.02 per step**. The agent only earns reward for setting a new depth record, so it can't collect reward by standing still at a shallow depth.

**Actions (5):** do nothing · forward · jump · look right · look left

#### Six training runs

| Run | What changed | Result |
|:--:|:--|:--|
| v1 | Baseline: 500-step episodes, `ent_coef` 0.005, frameskip 2 | Never left spawn · 0% |
| v2 | Separate critic LSTM, reworked reward | Reached about −33, couldn't go deeper |
| v3 | Episodes 500 → 2,500 steps | ~94%, **but** a torch bug made the caves bright ⚠️ |
| v4 | Torch bug fixed (dim caves) | Stuck near spawn · 0% |
| v5 | `ent_coef` 0.005 → **0.03** (more exploration) | Got unstuck, reached about −15 · 0% |
| **v6** | frameskip 2 → **4** | **Solved: ~88% in training** ✅ |

#### Final test of v6 on 30 caves it never trained on

| Mode | Success (below y = −35) |
|:--|:--:|
| Samples from its action probabilities (stochastic) | **83%** |
| Always picks its top action (deterministic) | **93%** |

**What we learned**
- 🔑 **Exploration was the bottleneck.** v4 and v5 show that with too little exploration, the agent settles on one behavior early and stops exploring.
- ⏱️ **Frameskip 4 was the change that solved it.** Each action lasts longer, so the agent gets to see what its moves actually do.
- 💡 **Lighting matters.** v3's bright torches made the task much easier. We report v3 honestly as an accidental "bright landmarks" test.
- ⚠️ In deterministic mode, the agent got stuck at spawn in one cave. Fix for the demo: switch to random sampling if it hasn't gone deeper in 100 steps.

<div align="right"><sub><a href="#s7">◀ Prev</a> · <a href="#s9">Next ▶</a></sub></div>

---

<a id="s9"></a>
## 💎 Slide 9 / 9 — Stage 2 Results: ProcDungeons-v0 🔄

**Task:** cross up to 4 randomly generated rooms connected by narrow corridors, survive the monsters, find the **diamond** in the room farthest from spawn, and **hit it** with the sword (`dig`).

**Same setup as Speleo:** RecurrentPPO, separate actor and critic LSTMs, 64×64 RGB, frameskip 4, 8 parallel dungeons.

#### Run history: each fix exposed the next problem

| Run | What changed | What the agent did |
|:--:|:--|:--|
| v1 | Native rewards + step penalty | **Ran into monsters on purpose**: dying early cost less than exploring |
| v2 | Death penalty −2.5, action mapping fixed | Stared into a corner swinging its sword |
| v3 | + reward for visiting new 2×2 grid cells, + penalty for not moving | Slid along walls while staring at them |
| v4 | + reward for new view directions, + penalty for staring at a wall | Turned its back to monsters (it had no backward action) |
| v5 | + **backward** action (6 actions) | Backed around the walls of one room |
| v6 | Simpler reward: +1.5 per kill, +0.04 per new 2×2 cell, −0.003 per step | Fought in open space, but **stayed in the first rooms**. 0% after 1.3M steps |
| v7 | Coarser grid (4×4 cells, +0.08 each), wall-bump penalty | **Reached the diamond room** (~10% of episodes) but never hit the diamond |
| v8 | +1.0 the first time it sees the diamond, 1.5M steps | Cleared the guards, then **just missed the diamond** (camera couldn't look down) |
| v9 | Too many changes at once | ❌ Failed, reverted to v8 |
| v10 | **Started from v8's saved model** at 450k steps, + look up/down (8 actions) | 🎉 **First diamond wins**, but it started staring at the cyan sky to get the "saw diamond" bonus |
| v11 | Sky fix (count only diamond-sized cyan patches), lower `ent_coef` and learning rate | Best version with reward shaping: **reaches the diamond room in ~20% of episodes**, 1.5–3% wins |
| v12 | **Shaping removed**: only the game's own rewards; `gamma` 0.997 | Reached the diamond room less often (3–6%), but **converted far more of those visits into wins** |

#### Best results so far

| Metric | v11 (shaped) | v12 (game rewards only) |
|:--|:--:|:--:|
| Reaches the diamond room (`saw_diamond_rate`) | **~20%** | ~3–6% |
| Monster kills per episode | ~0.53 | ~0.65–0.70 |
| Rooms/cells explored per episode | ~15.8 | ~10–12 |
| Win rate (rolling) | 1.5–3.1% | 1.5–2.2% |

**What we learned**
- 🎯 **The agent exploits loopholes in the reward.** Each shaping term got exploited: dying early (v1), staring at corners (v2–v5), farming one room (v6), gazing at the sky (v10).
- 🧭 **Reward based on coordinates sped up debugging.** The policy itself only ever sees pixels. `player_pos` is used only inside the training reward.
- 🔁 **Starting from a saved model works.** It's how v10 learned new actions without losing its navigation and combat skills.

**Next (v13):** start from v11's saved model, make kills worth almost nothing (−0.45 kill bonus) so the agent stops farming monsters in the first rooms, keep a small exploration bonus (+0.03), and train only the value network (critic) for the first 40k steps.

<div align="right"><sub><a href="#s8">◀ Prev</a> · <a href="#top">⬆ Top</a></sub></div>

---

## 🧪 Gaps to Cover Before the Final Report

- [ ] Confirm the 30 Speleo test caves were not used in training (Bob: they were 30 × 2 caves different from training)
- [ ] Final ProcDungeons test on new dungeons it has never seen (e.g., seeds 1000–1099)
- [ ] Rewrite any text copied from Gemini in our own words, and keep claims no stronger than one run supports
- [ ] Demo video of Speleo v6 (deterministic, with the switch to random sampling) + best ProcDungeons model
- [ ] Optional: RND / NGU curiosity as a pure-pixel replacement for the coordinate-based exploration bonus

---

## 🚀 Quick Start (Colab)

```python
# 1. Restore the saved Craftium build from Drive (about 1 minute)
from google.colab import drive
drive.mount('/content/drive')
!tar -xzf /content/drive/MyDrive/craftium_cache/craftium.tar.gz -C /content
!pip install -q --no-deps -e /content/craftium
!pip install -q stable-baselines3 sb3-contrib imageio imageio-ffmpeg pyvirtualdisplay

# 2. Train / evaluate / record Speleo (GPU runtime)
!python train.py --env-dir ./envs/random_speleo --run-name rppo-speleo-v6 --frameskip 4 --ent-coef 0.03
!python eval_agent.py --model final_model.zip --vecnorm vecnormalize.pkl --episodes 30 --deterministic
!python record_agent.py --model final_model.zip --vecnorm vecnormalize.pkl --out speleo_pov.mp4 --deterministic
```
<sub>Training locally ran 8 caves in parallel. On Colab, try <code>--num-envs 4</code>.</sub>

---

<a id="refs"></a>
## 📚 References

1. **Craftium:** Malagón, M., Ceberio, J., & Lozano, J. A. (2024). *Craftium: Bridging Flexibility and Efficiency for Rich 3D Single- and Multi-Agent Environments.* [arXiv:2407.03969](https://arxiv.org/abs/2407.03969)
2. **PPO:** Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal Policy Optimization Algorithms.* [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
3. **Curiosity (RND):** Burda, Y., Edwards, H., Storkey, A., & Klimov, O. (2018). *Exploration by Random Network Distillation.* ICLR 2019. [arXiv:1810.12894](https://arxiv.org/abs/1810.12894)
4. **RecurrentPPO:** Stable-Baselines3 Contrib. <https://sb3-contrib.readthedocs.io/en/master/modules/ppo_recurrent.html>
5. Craftium GitHub: <https://github.com/mikelma/craftium>
6. Craftium docs, Observations & Actions: <https://craftium.readthedocs.io/en/latest/obs-and-acts/>

---

<div align="center">

### 👥 Team

| Sebastian M |  Bob G | Piyaporn P |
|:--:|:--:|:--:|
| Lead and run ProcDungeons a new version | Colab setup + PPO/NGU notebook · README & progress video | RecurrentPPO pipeline · Speleo v1–v6 · ProcDungeons v1–v12 |

<sub>Principles of AI · Rutgers University · Fall 2026</sub>

**[⬆ Back to top](#top)**

</div>
