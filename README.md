<a id="top"></a>
<div align="center">
# 🕳️ Autonomous Underground Cave / Maze Exploration in a Voxel Simulation
 
### *Teaching an AI to explore 3D caves using nothing but pixels*
 
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-API-0081A5)
![Craftium](https://img.shields.io/badge/Env-Craftium%20%2F%20Luanti-6DB33F)
![Algorithm](https://img.shields.io/badge/RL-PPO%20%2B%20RND-blueviolet)
![Colab](https://img.shields.io/badge/Run%20on-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![Status](https://img.shields.io/badge/status-training%20in%20progress-orange)
 
<img src="assets/cover.jpg" width="760" alt="Autonomous Cave Exploration"/>
**Sebastian M · Piyaporn P · Bob G**<br/>
Principles of AI (16:198:530:01) · Instructor: Bernhard Firner · Rutgers University · Fall 2026
 
<br/>
| ▶️ [Progress Video](#video) | 🎬 [V3 · V6 · V8](#agent-videos) | 📍 [Where We Are Now](#status) | 🗺️ [Process](#process) | 🎯 [Goals](#s3) | ⚙️ [Setup](#s6) | 🧠 [Method](#s7) | 🧪 [Experiments](#s8) | 📚 [References](#refs) |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
 
</div>
---
 
<a id="video"></a>
## ▶️ Progress Video
 
<div align="center">
<!-- 1) Upload the full video to YouTube as UNLISTED and replace VIDEO_ID below.        -->
<!-- 2) Put a 5–10 s clip of the agent at assets/agent_demo.gif and uncomment the line. -->
<!-- ![Agent exploring a cave](assets/agent_demo.gif) -->
 
[![Watch the progress video](https://img.youtube.com/vi/VIDEO_ID/maxresdefault.jpg)](https://www.youtube.com/watch?v=VIDEO_ID)
 
*Click to watch the 7-minute progress update*
 
| Chapter | Presenter | Jump to |
|:--|:--|:--:|
| 1 · Problem & environment | Sebastian M | [0:00](https://www.youtube.com/watch?v=VIDEO_ID&t=0s) |
| 2 · Training setup & baseline | Bob G | [2:15](https://www.youtube.com/watch?v=VIDEO_ID&t=135s) |
| 3 · Curiosity reward & demo | Piyaporn P | [4:30](https://www.youtube.com/watch?v=VIDEO_ID&t=270s) |
| 4 · Next steps | All | [6:30](https://www.youtube.com/watch?v=VIDEO_ID&t=390s) |
 
</div>
<a id="agent-videos"></a>
### 🎬 Agent Demo Videos: V3 → V6 → V8
 
<div align="center">
<table>
<tr>
<th align="center">🔹 Version 3</th>
<th align="center">🔸 Version 6</th>
<th align="center">⭐ Version 8 (latest)</th>
</tr>
<tr>
<td align="center">
<a href="https://youtube.com/shorts/wRc9AaIcsj0">
<img src="https://img.youtube.com/vi/wRc9AaIcsj0/hqdefault.jpg" width="260" alt="Agent V3 demo video"/>
</a>
<br/>
<a href="https://youtube.com/shorts/wRc9AaIcsj0"><b>▶️ Watch V3</b></a>
</td>
<td align="center">
<a href="https://youtube.com/shorts/fiq2Kh5G8qU">
<img src="https://img.youtube.com/vi/fiq2Kh5G8qU/hqdefault.jpg" width="260" alt="Agent V6 demo video"/>
</a>
<br/>
<a href="https://youtube.com/shorts/fiq2Kh5G8qU"><b>▶️ Watch V6</b></a>
</td>
<td align="center">
<a href="https://youtu.be/GyYg9zq8Rdg">
<img src="https://img.youtube.com/vi/GyYg9zq8Rdg/hqdefault.jpg" width="260" alt="Agent V8 demo video"/>
</a>
<br/>
<a href="https://youtu.be/GyYg9zq8Rdg"><b>▶️ Watch V8</b></a>
</td>
</tr>
<tr>
<td valign="top">
**Setup:** _[e.g., PPO baseline, X steps]_<br/>
**What we see:** _[e.g., moves forward but gets stuck at walls]_
 
</td>
<td valign="top">
**Setup:** _[e.g., PPO + RND, tuned reward, X steps]_<br/>
**What we see:** _[e.g., explores side tunnels, reaches greater depth]_
 
</td>
<td valign="top">
**Setup:** _[what changed in V8]_<br/>
**What we see:** _[best behavior so far]_
 
</td>
</tr>
</table>
*Click a thumbnail to watch on YouTube.*
 
</div>
---
 
<a id="status"></a>
## 📍 Where We Are Now
 
> **Current phase: ③ Baseline training + ④ Curiosity module, running in parallel**
 
```
 ① Proposal   ② Env setup   ③ Baseline PPO   ④ Curiosity (RND)   ⑤ Evaluation   ⑥ Final demo
 ██████████   ██████████    ██████░░░░       ███░░░░░░░          ░░░░░░░░░░     ░░░░░░░░░░
    100%         100%          ~60%              ~30%                 0%             0%
```
<sub>Update these bars as you go. Percentages are estimates.</sub>
 
| | Milestone | Owner | Status |
|:--:|:--|:--|:--:|
| ① | Project proposal presented (Oct 21, 2026) | All | ✅ Done |
| ② | Craftium running headless in Colab (Xvfb + RecordVideo) | All | ✅ Done |
| ② | Shared team Colab notebook, so everyone runs the same setup | Piyaporn P | ✅ Done |
| ③ | Baseline PPO + CNN agent on `Craftium/Speleo-v0` | Bob G | 🔄 In progress |
| ④ | Curiosity reward (Random Network Distillation) | Piyaporn P | 🔄 In progress |
| ⑤ | Baseline vs. PPO + RND comparison | All | ⬜ Planned |
| ⑥ | Stretch: `Craftium/ProcDungeons-v0` | All | ⬜ Stretch |
| ⑥ | Final demo + report | All | ⬜ Planned |
 
> ✅ done · 🔄 in progress · ⬜ planned
 
<details>
<summary><b>📝 Latest update log</b> (click to expand)</summary>
| Date | Update |
|:--|:--|
| Oct 21, 2026 | Proposal presented: Craftium + PPO + curiosity (RND) |
| Nov 2026 | Switched the full pipeline to Craftium; shared Colab notebook created |
| Nov 2026 | Baseline training runs started on Speleo-v0; RND module in development |
| Nov 2026 | Agent demo videos recorded: [V3](https://youtube.com/shorts/wRc9AaIcsj0) and [V6](https://youtube.com/shorts/fiq2Kh5G8qU) |
| Nov 2026 | Latest agent: [V8](https://youtu.be/GyYg9zq8Rdg) |
| _next_ | Reward curves + baseline vs. curiosity comparison |
 
</details>
---
 
<a id="process"></a>
## 🗺️ Project Process
 
```mermaid
flowchart LR
    P1["① Proposal<br/>Oct 21"]:::done --> P2["② Env Setup<br/>Craftium + Colab"]:::done
    P2 --> P3["③ Baseline<br/>PPO + CNN"]:::now
    P2 --> P4["④ Curiosity<br/>RND bonus"]:::now
    P3 --> P5["⑤ Evaluate<br/>baseline vs RND"]:::todo
    P4 --> P5
    P5 --> P6["⑥ Stretch<br/>ProcDungeons"]:::todo
    P5 --> P7["🎬 Final Demo<br/>+ Report"]:::todo
    P6 -.-> P7
 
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
    Proposal & deck            :done,   p1, 2026-10-01, 2026-10-21
    section Build
    Env setup (Colab + Xvfb)   :done,   p2, 2026-10-22, 2026-11-07
    Baseline PPO on Speleo-v0  :active, p3, 2026-11-08, 2026-11-30
    Curiosity reward (RND)     :active, p4, 2026-11-15, 2026-12-05
    section Results
    Evaluation & comparison    :        p5, 2026-12-01, 2026-12-08
    Stretch: ProcDungeons-v0   :        p6, 2026-12-03, 2026-12-10
    Final demo + report        :crit,   p7, 2026-12-08, 2026-12-14
```
<sub>Dates after Oct 21 are our working plan. Adjust them to the course's actual deadlines.</sub>
 
---
 
<a id="s1"></a>
## 🟦 Slide 1 / 8 — The Question
 
<div align="center">
<img src="assets/hero.jpg" width="760" alt="How to teach an AI to explore caves?"/>
</div>
<div align="right"><sub><a href="#s2">Next ▶</a></sub></div>
---
 
<a id="s2"></a>
## 🟦 Slide 2 / 8 — Problem Difficulty & Prior Work
 
<div align="center">
<img src="assets/timeline.jpg" width="760" alt="Timeline: 2016 Project Malmo, 2019 MineRL, 2025 Craftium"/>
</div>
| 🧱 The Challenge | 🕰️ Prior Work | 🚀 Our Approach |
|:--|:--|:--|
| Standard RL struggles in 3D visual mazes because of **partial observability** (walls made of identical-looking pixels) and **sparse rewards**. Without an incentive to explore, policies collapse into **local minima**. | **Project Malmo** (Microsoft, 2016) and **MineRL** (CMU, 2019) used Minecraft's voxel sandbox for deep RL and imitation learning, but they are **slow, expensive, and inflexible**. | **Craftium** (ICML 2025), a fast C++ engine built on **Luanti**, avoids those legacy bottlenecks. On top of it we add **curiosity-driven RL**. |
 
<div align="right"><sub><a href="#s1">◀ Prev</a> · <a href="#s3">Next ▶</a></sub></div>
---
 
<a id="s3"></a>
## 🎯 Slide 3 / 8 — Project Overview & Core Goals
 
> ### 🏁 Primary Objective
> Train a **vision-based RL agent** to navigate, explore, and map 3D cave systems in Craftium.
 
<div align="center">
<img src="assets/goals.jpg" width="640" alt="Stage 1 Speleo-v0, Stage 2 ProcDungeons-v0"/>
</div>
| | Goal | Environment | Difficulty |
|:--:|:--|:--|:--:|
| 🔦 **Stage 1** | Explore a closed procedural cave and reach the **bottom as fast as possible** | `Craftium/Speleo-v0` | 🟢 Feasible in our time frame |
| 💎 **Stage 2** *(stretch)* | Survive a **monster dungeon** and find the goal (e.g., a diamond) | `Craftium/ProcDungeons-v0` | 🟠 Harder: sparse reward and monsters |
 
**Input:** only `64 × 64 × 3` RGB pixels. The agent gets no map and no coordinates.
 
<div align="right"><sub><a href="#s2">◀ Prev</a> · <a href="#s4">Next ▶</a></sub></div>
---
 
<a id="s4"></a>
## 🧩 Slide 4 / 8 — Learned Rules & Emergent Behaviors
 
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
## ⚡ Slide 5 / 8 — Why Craftium?
 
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
## ⚙️ Slide 6 / 8 — Environment Setup
 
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
<div align="right"><sub><a href="#s5">◀ Prev</a> · <a href="#s7">Next ▶</a></sub></div>
---
 
<a id="s7"></a>
## 🧠 Slide 7 / 8 — Machine Learning Methodology
 
> ### 🔁 How the Agent Learns
> The agent is **not** programmed with a pathfinding algorithm. It learns a policy by trial and error inside Craftium, using only **what it sees** (pixels) and **the rewards it gets**.
 
<div align="center">
<img src="assets/learning_loop.jpg" width="700" alt="Learning loop diagram"/>
</div>
```mermaid
flowchart LR
    A["🖼️ Visual Frame<br/>last 4 frames"] --> B["🧠 CNN Encoder"]
    B --> C["📊 Policy"]
    C --> D["🎮 Action<br/>1 of 7"]
    D --> E["🌍 Craftium"]
    E -->|extrinsic reward| F["🔧 PPO Update"]
    E -.->|"✨ curiosity bonus (RND)"| F
    F -->|refine weights| B
```
 
**Total reward = environment reward + β × curiosity bonus**
 
| Component | Role |
|:--|:--|
| **PPO** | Stable policy-gradient updates using the clipped objective |
| **CNN encoder** | Turns raw pixels into features |
| **RND** | A predictor network tries to match a fixed random network. High prediction error means a *new* state, which earns a bonus reward and pushes the agent to explore |
 
<div align="right"><sub><a href="#s6">◀ Prev</a> · <a href="#s8">Next ▶</a></sub></div>
---
 
<a id="s8"></a>
## 🧪 Slide 8 / 8 — Experiments & Results *(in progress)*
 
**Plan:** train **PPO baseline** and **PPO + RND** on `Speleo-v0` with the same step budget and seeds, then compare.
 
| Metric | What it tells us | PPO baseline | PPO + RND |
|:--|:--|:--:|:--:|
| Mean episode reward | Overall task performance | _TBD_ | _TBD_ |
| Max depth reached | Does it actually go *down*? | _TBD_ | _TBD_ |
| Steps to reach bottom | How efficient it is | _TBD_ | _TBD_ |
| Unique positions visited | How much it explores | _TBD_ | _TBD_ |
| Training steps / wall time | Compute cost | _TBD_ | _TBD_ |
 
<!-- Add plots once you have them: -->
<!-- <img src="assets/reward_curve.png" width="600"/> -->
 
**Agent versions so far:**
 
| Version | Video | Change from previous version | Result |
|:--:|:--:|:--|:--|
| V3 | [▶️ Short](https://youtube.com/shorts/wRc9AaIcsj0) | _[what changed]_ | _[depth / reward / behavior]_ |
| V6 | [▶️ Short](https://youtube.com/shorts/fiq2Kh5G8qU) | _[what changed]_ | _[depth / reward / behavior]_ |
| **V8** ⭐ | [▶️ Video](https://youtu.be/GyYg9zq8Rdg) | _[what changed]_ | _[depth / reward / behavior]_ |
 
<sub>Side-by-side thumbnails are in the <a href="#agent-videos">Agent Demo Videos</a> section.</sub>
 
<div align="right"><sub><a href="#s7">◀ Prev</a> · <a href="#top">⬆ Top</a></sub></div>
---
 
## 🚀 Quick Start
 
```bash
# In Google Colab (GPU runtime)
!apt-get install -y xvfb
!pip install craftium gymnasium stable-baselines3   # see the Craftium docs for the full install steps
 
# Start a virtual display, then train
!Xvfb :1 -screen 0 1024x768x24 &
%env DISPLAY=:1
!python train.py --env Craftium/Speleo-v0 --algo ppo        # baseline
!python train.py --env Craftium/Speleo-v0 --algo ppo --rnd  # with curiosity
```
<sub>Adjust the commands to match the team notebook. File and flag names here are placeholders.</sub>
 
---
 
<a id="refs"></a>
## 📚 References
 
1. **Craftium:** Malagón, M., Ceberio, J., & Lozano, J. A. (2024). *Craftium: Bridging Flexibility and Efficiency for Rich 3D Single- and Multi-Agent Environments.* [arXiv:2407.03969](https://arxiv.org/abs/2407.03969)
2. **PPO:** Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal Policy Optimization Algorithms.* [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
3. **Curiosity (RND):** Burda, Y., Edwards, H., Storkey, A., & Klimov, O. (2018). *Exploration by Random Network Distillation.* ICLR 2019. [arXiv:1810.12894](https://arxiv.org/abs/1810.12894)
4. Craftium GitHub: <https://github.com/mikelma/craftium>
5. Craftium docs, Observations & Actions: <https://craftium.readthedocs.io/en/latest/obs-and-acts/>
---
 
<div align="center">
### 👥 Team
 
| Sebastian M | Bob G | | Piyaporn P 
|:--:|:--:|:--:|
| Problem & environment | Curiosity reward (RND) · team Colab | Training & baseline |
 
<sub>Principles of AI · Rutgers University · Fall 2026</sub>
 
**[⬆ Back to top](#top)**
 
</div>
 