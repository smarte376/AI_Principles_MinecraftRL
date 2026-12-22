<a id="top"></a>
<div align="center">

# 🕳️ Autonomous Cave & Dungeon Exploration in a Voxel World

### *Teaching AI agents to explore 3D caves and dungeons they have never seen*

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-API-0081A5)
![Craftium](https://img.shields.io/badge/Env-Craftium%20%2F%20Luanti-6DB33F)
![Algorithm](https://img.shields.io/badge/RL-RecurrentPPO%20%C2%B7%20PPO%20%2B%20NGU-blueviolet)
![Speleo](https://img.shields.io/badge/Speleo--v0-solved%20✓%2083%25-2ea44f)
![Dungeons](https://img.shields.io/badge/ProcDungeons--v0-solved%20✓%2096%25-2ea44f)

<img src="assets/cover_final.jpg" width="760" alt="Autonomous Cave and Dungeon Exploration in a Voxel World"/>

**Sebastian M  · Bob G · Piyaporn** <br/>
Principles of AI (16:198:530:01) · Instructor: Bernhard Firner · Rutgers University · Fall 2026

📄 [**Final report (PDF)**](docs/CS530_Final_Report.pdf) · 🖥️ [**Final presentation**](https://docs.google.com/presentation/d/1YosAbDpkFmYinlUO3GTw_4A7SFv17LHZ/edit?usp=sharing&ouid=108829890248919116720&rtpof=true&sd=true)

<br/>

| ▶️ [Videos](#video) | 🏆 [Results](#results) | 📍 [Status](#status) | 🎯 [Tasks](#tasks) | 🔦 [Speleo](#speleo) | 💎 [ProcDungeon](#dungeon) | 🐞 [Bugs Found](#bugs) | ✅ [Conclusion](#conclusion) | 📚 [References](#refs) |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|

</div>

---

<a id="video"></a>
## ▶️ Demo Videos

<div align="center">

<table>
<tr>
<th align="center">🔦 Speleo: final agent (v6)</th>
<th align="center">💎 ProcDungeon: final agent (v17.3)</th>
</tr>
<tr>
<td align="center">
<a href="https://youtu.be/cnwws8xtnLk">
<img src="https://img.youtube.com/vi/cnwws8xtnLk/hqdefault.jpg" width="380" alt="Speleo final agent video"/>
</a>
<br/>
<a href="https://youtu.be/cnwws8xtnLk"><b>▶️ Watch Speleo</b></a>
</td>
<td align="center">
<a href="https://youtu.be/Rz_c3td97oA">
<img src="https://img.youtube.com/vi/Rz_c3td97oA/hqdefault.jpg" width="380" alt="ProcDungeon final agent video"/>
</a>
<br/>
<a href="https://youtu.be/Rz_c3td97oA"><b>▶️ Watch ProcDungeon</b></a>
</td>
</tr>
</table>

*Click a thumbnail to watch on YouTube.*

</div>

<details>
<summary><b>🎬 Earlier progress videos</b> (click to expand)</summary>

| Video | What it shows |
|:--|:--|
| [Speleo v3](https://youtube.com/shorts/wRc9AaIcsj0) | ~94% success, but a bug drew the torches as big bright blocks, which made the caves much easier |
| [Speleo v6](https://youtube.com/shorts/fiq2Kh5G8qU) | First run that solved the dim caves (frameskip 2 → 4) |
| [ProcDungeons v8](https://youtu.be/GyYg9zq8Rdg) | Early shaped-reward agent: reaches the diamond room but just misses the diamond |

</details>

---

<a id="results"></a>
##  Results at a Glance

> **Both tasks are solved, on maps the agents never saw during training.**

| Task | Agent | Success on unseen maps | Our goal |
|:--|:--|:--:|:--:|
| 🔦 **Speleo** | RecurrentPPO v6 | **83%** of 30 caves (stochastic) | 80% ✅ |
| 💎 **ProcDungeon** | **v17.3: PPO + NGU novelty** (final) | **96%** of 50 dungeons (48 / 50) | 30% ✅ |
| 💎 ProcDungeon | Pure PPO (at1200k), sparse reward | 66% (33 / 50) * | 30% ✅ |
| 💎 ProcDungeon | v15.2, dense rewards | 46% (23 / 50) * | 30% ✅ |

<sub>* Measured before we fixed two game bugs (see <a href="#bugs">Bugs Found</a>); we expect both scores to rise on the fixed game.</sub>

<div align="center">
<img src="assets/fig17_benchmark.png" width="860" alt="Success rates and episode outcomes of all ProcDungeon agents on the 50-map benchmark"/>
<br/><sub><b>Figure 17.</b> a) Success on the 50-map benchmark. b) How each episode ended (won / died / timed out). All v17.3 results use the stochastic policy.</sub>
</div>

---

<a id="status"></a>
## 📍 Project Status

> **All milestones are done ✅**

```
 ① Proposal   ② Env setup   ③ Speleo-v0      ④ ProcDungeons-v0   ⑤ Final eval    ⑥ Demo + report
 ██████████   ██████████    ██████████       ██████████          ██████████      ██████████
    100%         100%       SOLVED (83%)     SOLVED (96%)          Done            Done
```

| | Milestone | Status |
|:--:|:--|:--:|
| ① | Project proposal presented (Oct 21, 2026) | ✅ |
| ② | Craftium built headless in Colab (Xvfb), with a saved build on Drive that restores in about 1 minute | ✅ |
| ② | Custom random-cave environment (`envs/random_speleo`): a new dim cave with floor torches on every reset | ✅ |
| ③ | **Speleo-v0 solved:** RecurrentPPO v6, **83%** of 30 unseen caves (stochastic) | ✅ |
| ④ | ProcDungeons-v0: three agents (pure PPO, dense rewards, NGU novelty) on the same 50 held-out maps | ✅ |
| ④ | Found and fixed two game bugs (dig lock, diamond unloading): v17.3 **64% → 96%** with no retraining | ✅ |
| ⑤ | Harder tests: 12 to 20 rooms, 50 new maps each | ✅ |
| ⑥ | Final demo videos, presentation and report | ✅ |

<details>
<summary><b>📝 Update log</b> (click to expand)</summary>

| Date | Update |
|:--|:--|
| Oct 21, 2026 | Proposal presented: Craftium + PPO + curiosity |
| Oct 2026 | First Colab notebook: PPO + NGU curiosity. The agent locked into one action early (entropy dropped to near 0) |
| ~Nov 16–17, 2026 | Switched to **RecurrentPPO (CNN + LSTM)** with 8 parallel random caves. Speleo v1–v6 |
| Nov 17, 2026 | **Speleo v6 solved:** 83% (stochastic) / 93% (deterministic) on 30 caves it never trained on |
| ~Nov 18–22, 2026 | ProcDungeons v1–v12: reward shaping, a larger action set, fine-tuning from saved models |
| Dec 2026 | Pure PPO curriculum (at1200k, 66%) and the dense-reward agent v15.2 (46%) on the 50-map benchmark |
| Dec 2026 | **v17.3** (PPO + NGU novelty, no distance reward, no LSTM) |
| Dec 2026 | Found the **dig-lock** and **diamond-unloading** bugs: v17.3 reaches **96%** |
| Dec 2026 | Speleo re-evaluated in Colab (80% stochastic); harder 12–20 room tests; final report and presentation |

</details>

```mermaid
flowchart LR
    P1["① Proposal<br/>Oct 21"]:::done --> P2["② Env setup<br/>Craftium + Colab"]:::done
    P2 --> P3["③ Speleo-v0<br/>v1 → v6 ✅ 83%"]:::done
    P3 --> P4["④ ProcDungeons-v0<br/>early v1 → v12"]:::done
    P4 --> P5["Pure PPO at1200k<br/>66%"]:::done
    P4 --> P6["Dense rewards v15.2<br/>46%"]:::done
    P4 --> P7["PPO + NGU v17.3<br/>96% ✅"]:::done
    P7 --> P8["🐞 Bug fixes<br/>64% → 96%"]:::done
    P8 --> P9["⑤ Harder maps<br/>12–20 rooms"]:::done
    P9 --> P10["🎬 Demo + Report ✅"]:::done

    classDef done fill:#2ea44f,stroke:#1b7f3b,color:#fff
```

---

<a id="tasks"></a>
## 🎯 The Two Tasks

We trained reinforcement learning (RL) agents in **Craftium**, a research platform built on the Luanti voxel engine. Every evaluation map is generated at random and **was never seen during training**, so the agent can't memorize levels.

<table>
<tr>
<td width="50%" align="center">
<img src="assets/fig01_speleo.jpg" width="300" alt="Craftium Speleo-v0"/>
<br/><b>🔦 Speleo-v0</b><br/>
Descend a dark, winding cave. Success = getting below y = −35 (the floor is at y = −45) within 2,500 steps.
</td>
<td width="50%" align="center">
<img src="assets/fig02_procdungeon.jpg" width="300" alt="Craftium ProcDungeons-v0"/>
<br/><b>💎 ProcDungeons-v0</b><br/>
Explore a maze-like dungeon with monsters, find the diamond, and strike it (+10).
</td>
</tr>
</table>

<sub>Images: Craftium GitHub.</sub>

**No hand-coded rules:** no A\* pathfinding, no pre-mapped terrain. Every agent learns from first-person camera frames and rewards. Two of the three ProcDungeon agents also get a small local map of nearby walls.

<div align="center">
<img src="assets/fig03_agents_compared.png" width="900" alt="Inputs and outputs of the four agents"/>
<br/><sub><b>Figure 3.</b> Inputs and outputs of the four agents. The three ProcDungeon agents differ in almost every row, so we compare them as whole systems rather than as a controlled ablation.</sub>
</div>

---

<a id="speleo"></a>
##  Speleo-v0 

### How the agent learns

<div align="center">
<img src="assets/fig04_speleo_learning_loop.jpg" width="760" alt="Speleo learning loop"/>
<br/><sub><b>Figure 4.</b> Each step, one 64×64 frame goes through the CNN. The actor LSTM keeps memory and picks an action; the critic LSTM estimates the value. RecurrentPPO updates everything (n_steps 512, batch 1024, 4 epochs, 8 caves in parallel).</sub>
</div>

### Shaping the reward

Craftium's default reward is the agent's negative height, so once below y = 0 it kept collecting reward by **standing still**. We replaced it with a progress reward: **+5 per block below the deepest point so far**, and **−0.02 per step**. One block of new depth pays for 250 steps of searching.

<div align="center">
<img src="assets/fig05_speleo_reward.jpg" width="760" alt="Speleo reward shaping"/>
</div>

### Six training runs

| Run | What changed | Result (training) |
|:--:|:--|:--|
| v1 | 500 decisions per episode, entropy coefficient 0.005, frameskip 2 | Stayed at the start · 0% |
| v2 | Separate critic LSTM, reworked depth reward | Reached about y = −33, just short of the goal |
| v3 | Raised the limit to 2,500 decisions | ~94%, **but** a bug made the torches large and bright ⚠️ |
| v4 | Torch rendering fixed (dim caves) | Stalled near the start again · 0% |
| v5 | Entropy coefficient 0.005 → 0.03 | Explored to about y = −15 · 0% |
| **v6** | **Each action held 4 ticks instead of 2** | **~88% in training** ✅ |

<table>
<tr>
<td width="50%" align="center">
<img src="assets/fig06_torch_bug.png" width="420" alt="How the torch bug changed the view"/>
<br/><sub><b>Figure 6.</b> The bright-torch bug (v1–v3) marked the path with glowing cubes. After the fix, each torch covers only 2–4 pixels.</sub>
</td>
<td width="50%" align="center">
<img src="assets/fig07_speleo_runs.png" width="420" alt="Training success by run"/>
<br/><sub><b>Figure 7.</b> Training success by run. v3's score came from the bug; v6 is the first run to succeed in the intended dim caves.</sub>
</td>
</tr>
</table>

<table>
<tr>
<td width="50%" align="center">
<img src="assets/fig08_tensorboard_v5_v6_depth.png" width="420" alt="TensorBoard depth and success, v5 vs v6"/>
<br/><sub><b>Figure 8.</b> v5 (green) never got below about −15 and stayed near 0% success. v6 (orange) reached about −43 and ~90% success within 250k steps.</sub>
</td>
<td width="50%" align="center">
<img src="assets/fig09_tensorboard_v5_v6_reward.png" width="420" alt="TensorBoard episode length and reward, v5 vs v6"/>
<br/><sub><b>Figure 9.</b> v6's reward levels off near 175, matching an agent that reaches nearly the full ~45-block depth (45 × 5 − 50 ≈ 175).</sub>
</td>
</tr>
</table>

### Evaluation on 30 unseen caves

| Action selection | Original evaluation | Colab re-run | Colab: reached the floor (y = −45) |
|:--|:--:|:--:|:--:|
| Stochastic (samples from its action probabilities) | **83%** | **80%** (24 / 30) | 50% (15 / 30) |
| Deterministic (always the top action) | 93% | 70% (21 / 30) | 36.7% (11 / 30) |

In Colab, 4 of the 9 deterministic failures happened because the agent **never left its starting position**; no stochastic episode did that.

**What we learned**
-  **Action duration mattered most.** Holding each action for 4 ticks (v6) let the agent see the effect of its moves.
-  **Exploration was a bottleneck.** With too little exploration (v4) the agent settled on one behavior; more entropy (v5) got it moving.
-  **Visual landmarks make the task much easier.** We report v3 as an accidental "bright landmarks" test, not as a result of the intended task.

---

<a id="dungeon"></a>
## 💎 ProcDungeons-v0 

**Benchmark:** the same **50 held-out maps** for every agent: 8 rooms (5 to 10 blocks wide), up to 3 sand monsters, **2,800 steps**. Striking the diamond gives **+10** and ends the episode.

### How hard is the benchmark?

The diamond is on average **63 blocks** away along the shortest walkable path (up to 121), about **205 agent steps** at best. The 2,800-step limit is therefore about **14×** the optimal. A curriculum keeps a similar margin at every stage:

| Stage (v17.3 curriculum) | Shortest path, blocks: avg (max) | Minimum steps: avg (90th pct.) | Step limit |
|:--|:--:|:--:|:--:|
| 1: 2 small rooms, no monsters | 12 (14) | 61 (78) | 400 |
| 2: 3 rooms, no monsters | 21 (47) | 75 (140) | 1,000 |
| 3: 3 rooms, 1 monster per room | 21 (47) | 75 (140) | 1,200 |
| 4: 5 rooms, max 3 monsters | 41 (97) | 148 (251) | 2,000 |
| 5: 8 rooms, max 3 monsters | 63 (117) | 205 (306) | 2,800 |
| **The 50 held-out benchmark maps** | **63 (121)** | **209 (314)** | **2,800** |

### Three approaches

<details open>
<summary><b>1️⃣ Pure PPO (at1200k): sparse reward, 66%</b></summary>

- Stable-Baselines3 `CnnPolicy` PPO on **four stacked 128×128 RGB frames**; six actions (forward, turn left/right, look up/down, attack).
- **Only the +10 diamond reward**, no shaping. Two Lua changes: a taller diamond hit box (3.5 blocks) and a random starting direction.
- A long curriculum, then an LSTM agent trained to **imitate the best plain model** (95% agreement) before recurrent PPO. 5.4M plain + 1.2M recurrent steps.

<div align="center">
<img src="assets/fig10_pure_ppo_curriculum.png" width="860" alt="Pure PPO held-out success along its curriculum"/>
<br/><sub><b>Figure 10.</b> Held-out success along the curriculum. The drop after monsters are introduced is larger than any difference among the later models.</sub>
</div>

</details>

<details open>
<summary><b>2️⃣ Dense rewards (v15.2): 46%</b></summary>

- Recurrent PPO with an **IMPALA** residual network on a 64×64 image, plus a **13×13 grid of walls and visited cells** and a few status numbers (including an estimate of its own health).
- **Prioritized Level Replay** (half the episodes replay maps it can still learn from), 25% easier-stage episodes, 10% combat arena.
- Dense reward: **+0.05 per block closer to the diamond** along the maze (BFS), plus exploration, hit, kill, damage, death and time terms. 5.0M steps (13.2 hours).

| Event | Reward |
|:--|:--:|
| Strike the diamond | +10 (ends episode) |
| One block closer to the diamond (BFS path) | +0.05 |
| Enter a new cell | +0.005 |
| Hit a monster / kill a monster | +0.05 / +1.0 |
| Take damage | −0.05 per HP |
| Die | −2 (ends episode) |
| Every step | −0.0005 |

<div align="center">
<img src="assets/fig11_v15_2_training.png" width="860" alt="v15.2 training"/>
<br/><sub><b>Figure 11.</b> Success on replayed maps doubles while fresh-map success stays at 20–30%: PLR did not add a noticeable benefit.</sub>
</div>

</details>

<details open>
<summary><b>3️⃣ Novelty (v17.3, final): 96%</b></summary>

- Same IMPALA image network, but **no LSTM, no distance reward**, no PLR, no arena and no auxiliary wall head. Plain PPO.
- 13×13 grid with three channels: **walls the camera has actually seen**, cells it has seen, and its own trail.
- Reward: +10 diamond, +0.5 per kill, −0.05 per HP lost, −2 on death, −0.0005 per step, plus **0.01 × an NGU novelty bonus** (a per-episode 1/√n visit term times a lifelong RND factor).
- 4.2M steps in total (2.7M with 12.3° camera steps, then 1.5M with finer 6.7° steps), 10 games in parallel.

</details>

---

<a id="bugs"></a>
## 🐞 Environment Bugs We Found

During training, v17.3's failures were almost all timeouts where it **stood next to the diamond and punched it without collecting it**. Logging every punch near the diamond showed why: in wins, 31 on-target punches gave 29 collections; in timeouts, 56 gave **none**.

| Bug | Effect | Agents affected | Fix |
|:--|:--|:--|:--|
| Synchronous mode off by default | The game kept running while PPO updated | v15.2 (training only) | Synchronous mode on, pausing the game during updates |
| **Dig lock** | After one missed punch, the game kept digging the floor tile under the diamond and ignored every later punch | All agents | While attack is held, cast a ray from the eye and punch the diamond if it is hit first |
| **Diamond unloading** | Over ~32 blocks away, the game unloads the diamond and rebuilds it as a plain item: a punch gives no reward and doesn't end the episode | All agents | Restore the hit box and reward whenever it is rebuilt |

<div align="center">
<img src="assets/fig12_bug_fix_effect.png" width="860" alt="Effect of the diamond-unloading fix"/>
<br/><sub><b>Figure 12.</b> Same trained models, same 50 maps. a) Both v17.3 models go from 60–64% to <b>96%</b> without retraining. b) The gain is largest on the 14 maps where the diamond starts outside the loaded range (5 / 14 → 14 / 14).</sub>
</div>

**Was the novelty bonus overpowering the diamond reward?** (suggested by Prof. Firner) We resumed v17.3 for 1.5M more steps with novelty turned into a **pure penalty** (never positive). The result was the same: 30 / 50 before the unloading fix (vs. 32 / 50) and 48 / 50 after it. Novelty was not the cause.

---

## What the Final Agent Learned

<div align="center">
<img src="assets/fig13_critic_value.png" width="640" alt="Critic value estimates per checkpoint"/>
<br/><sub><b>Figure 13.</b> Critic value estimates for the same ~2,900 states, scored by every checkpoint. After the move to 8 rooms, the spawn's value rises from about 2.6 to 3.9, and won-episode states from 1.6 to 2.4, while lost-episode states fall from 0.6 to 0.4.</sub>
</div>

<div align="center">
<img src="assets/fig14_v17_3_wins.png" width="860" alt="Top-down paths of two v17.3 wins"/>
<br/><sub><b>Figure 14.</b> Top-down paths of two wins (dark = early, yellow = late). Below each map: the critic's value (purple) and the walking distance to the diamond (grey). V jumps to 8–10 in the last 10–20 steps, when the diamond comes into view.</sub>
</div>

<details>
<summary><b>More paths: timeouts and training-range maps</b> (click to expand)</summary>

<div align="center">
<img src="assets/fig15_v17_3_timeouts.png" width="860" alt="Two v17.3 timeouts"/>
<br/><sub><b>Figure 15.</b> Two timeouts recorded <i>before</i> the unloading fix: the agent reaches the diamond (grey line near 0), but the diamond had been rebuilt as a plain item that a punch could not collect.</sub>
<br/><br/>
<img src="assets/fig16_v17_3_more_wins.png" width="860" alt="More v17.3 wins"/>
<br/><sub><b>Figure 16.</b> a) A win on a training-range map. b) A win on the easy 3-room stage.</sub>
</div>

</details>

### Map 25: the "easy" map older agents lost

<table>
<tr>
<td width="45%" align="center">
<img src="assets/fig19_map25.png" width="340" alt="Evaluation map 25"/>
<br/><sub><b>Figure 19.</b> Map 25: the diamond is only 26 blocks away, down one branch of a four-way junction; the other three branches hold most of the floor and all three monsters.</sub>
</td>
<td width="55%" valign="top">

- **No pure PPO model ever won it**, and v15.2 timed out: it visited only 78 cells in 2,800 steps and spent the episode fighting and circling near spawn.
- **v17.3 won it in 5 of 6 evaluations.** In one, it came within 3 blocks at step 203, left, explored 221 more cells, and came back to strike the diamond at step 1,010.
- Of the 14 maps that no pure PPO model ever won, v15.2 won 3 and **v17.3 won all 14**.

</td>
</tr>
</table>

<div align="center">
<img src="assets/fig18_v15_2_by_distance.png" width="860" alt="v15.2 success by distance to the diamond"/>
<br/><sub><b>Figure 18.</b> For v15.2, path length is what makes a map hard: training success falls from 44% within 40 blocks to 0% beyond 100.</sub>
</div>

### Harder dungeons it never trained on

After the bug fixes, v17.3 wins almost every benchmark map, so we spread the rooms farther apart (dispersion 0.4 → 3.0) and tested **12 to 20 rooms**(50 new maps each), with up to 6 monsters.

| Dungeon | Median path (cells) | Step limit | Won / died / timed out | Median steps to win |
|:--|:--:|:--:|:--:|:--:|
| 12 rooms | 173 | 8,500 | **28** / 8 / 14 | 756 |
| 16 rooms | 205 | 10,000 | **18** / 11 / 21 | 1,279 |
| 18 rooms | 231 | 11,000 | **26** / 9 / 15 | 2,224 |
| 20 rooms | 239 | 11,500 | **15** / 12 / 23 | 1,664 |

<div align="center">
<img src="assets/fig20_bigger_dungeons.png" width="860" alt="v17.3 on larger unseen dungeons"/>
<br/><sub><b>Figure 20.</b> a) Outcomes per configuration. b) Success by path length over all 250 maps: 96% under 60 cells, about a third beyond 240.</sub>
</div>

It still wins **30–56%** of these much larger dungeons, although it never trained on more than 8 rooms. In timeouts it explored 520–600 cells but rarely came near the diamond: its wall sketch covers only the 13×13 area around it, so it re-searches places it has already been.

<details>
<summary><b> Early ProcDungeon experiments (v1–v12, shaped rewards)</b> (click to expand)</summary>

Before the three final approaches, we tried RecurrentPPO with hand-made reward shaping. Each fix exposed the next problem:

| Run | What changed | What the agent did |
|:--:|:--|:--|
| v1 | Native rewards + step penalty | Ran into monsters on purpose: dying early cost less than exploring |
| v2 | Death penalty −2.5, action mapping fixed | Stared into a corner swinging its sword |
| v3–v5 | New-cell rewards, staring penalties, a backward action | Slid along walls, backed around one room |
| v6 | Simpler reward: +1.5 per kill, +0.04 per new cell | Fought in the open but stayed in the first rooms |
| v7–v8 | Coarser grid, wall-bump penalty, +1.0 for seeing the diamond | Reached the diamond room but just missed the diamond |
| v10 | Started from v8's saved model, + look up/down | 🎉 First diamond wins, but it started staring at the cyan sky for the "saw diamond" bonus |
| v11–v12 | Sky fix, then shaping removed | 1.5–3% wins |

**Lesson:** the agent exploits every loophole in a shaped reward, which pushed us toward the sparse-reward, dense-BFS and novelty agents above.

</details>

---

<a id="conclusion"></a>
## Conclusion

-  **Speleo:** a progress reward, more exploration, and longer-held actions took the agent from 0% to **83%** on unseen caves, above our 80% goal.
-  **ProcDungeon:** the final agent **v17.3 wins 96%** of the 50 held-out maps, with **no reward for getting closer to the diamond and no memory**, once two game bugs were fixed. Pure PPO reached 66% and the dense-reward agent 46%, both measured with the bugs present. Every agent beat our 30% goal.
-  v17.3 still wins 30–56% of much larger dungeons (12–20 rooms) with no retraining.

**Lessons:** action timing mattered most for Speleo; checking the environment (recorded videos, punch logs) found bugs that were costing wins; a novelty bonus plus a local wall map beat distance shaping and memory.

**Next steps:** re-test the pure PPO and dense-reward agents on the fixed game, and give v17.3 a larger map memory for 12+ room dungeons.

---

## Infographic 

<div align="center">
 
<img src="assets/Autonomous_Voxel_Exploration_Infographic.png" width="860" alt="Autonomous_Voxel_Exploration_Infographic"/>
</div>
---

## Quick Start (Colab, Speleo)

```python
# 1. Restore the saved Craftium build from Drive (about 1 minute)
from google.colab import drive
drive.mount('/content/drive')
!tar -xzf /content/drive/MyDrive/craftium_cache/craftium.tar.gz -C /content
!pip install -q --no-deps -e /content/craftium
!pip install -q stable-baselines3 sb3-contrib imageio imageio-ffmpeg pyvirtualdisplay

# 2. Train / evaluate / record Speleo (GPU runtime)
!python train.py --env-dir ./envs/random_speleo --run-name rppo-speleo-v6 --frameskip 4 --ent-coef 0.03
!python eval_agent.py --model final_model.zip --vecnorm vecnormalize.pkl --episodes 30
!python record_agent.py --model final_model.zip --vecnorm vecnormalize.pkl --out speleo_pov.mp4
```
<sub>Training locally ran 8 caves in parallel. On Colab, try <code>--num-envs 4</code>. Stochastic evaluation (no <code>--deterministic</code>) gave the best results in our tests.</sub>

---


<a id="refs"></a>
## 📚 References

1. **Craftium:** Malagón, M., Ceberio, J., & Lozano, J. A. (2024). *Craftium: Bridging Flexibility and Efficiency for Rich 3D Single- and Multi-Agent Environments.* [arXiv:2407.03969](https://arxiv.org/abs/2407.03969) · [GitHub](https://github.com/mikelma/craftium) · [docs](https://craftium.readthedocs.io)
2. **PPO:** Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal Policy Optimization Algorithms.* [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
3. **Stable-Baselines3 and SB3-Contrib (RecurrentPPO):** Raffin, A., et al. <https://sb3-contrib.readthedocs.io>
4. **IMPALA:** Espeholt, L., et al. (2018). *IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures.* ICML 2018. [arXiv:1802.01561](https://arxiv.org/abs/1802.01561)
5. **Prioritized Level Replay:** Jiang, M., Grefenstette, E., & Rocktäschel, T. (2021). ICML 2021. [arXiv:2010.03312](https://arxiv.org/abs/2010.03312)
6. **Never Give Up (NGU):** Badia, A. P., et al. (2020). *Never Give Up: Learning Directed Exploration Strategies.* ICLR 2020. [arXiv:2002.06038](https://arxiv.org/abs/2002.06038)
7. **Random Network Distillation (RND):** Burda, Y., Edwards, H., Storkey, A., & Klimov, O. (2018). *Exploration by Random Network Distillation.* ICLR 2019. [arXiv:1810.12894](https://arxiv.org/abs/1810.12894)

---

<div align="center">

### 👥 Team

| Sebastian M |  Bob G | Piyaporn P |
|:--:|:--:|:--:|
| Lead · run ProcDungeons a new version  · Colab setup  |  Speleo v1–v6 · ProcDungeons v1–v12 · PPO/NGU notebook | Speleo a new version · README & progress video |

<sub>Principles of AI · Rutgers University · Fall 2026</sub>

**[⬆ Back to top](#top)**

</div>
