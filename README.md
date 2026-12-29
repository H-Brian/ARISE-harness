<h1><picture><source media="(prefers-color-scheme: dark)" srcset="media/hero-dark.svg"><img src="media/hero-light.svg" alt="ARISE Harness. No neural nets. No training. No human demos. Just code." width="100%"></picture></h1>

**ARISE Harness** is a recursive self-improvement harness for robot tasks. A coding agent writes a program for a robot task and refines it until it succeeds at a high success rate on held-out scenes (500 per task). The program that moves the robot is plain Python. Even perception is just code.

Part of the [Berkeley Agentic Robotics Toolkit](https://github.com/BerkeleyAutomation/Berkeley-Agentic-Robotics-Toolkit) and [Agentic Data Curation](https://github.com/YolandaXZhu/agentic-data-curation).

<img src="media/arise_loop.webp" alt="A robot arm puts bread into a pot on a stove, next to the graph and the code that move it. A dexterous hand opens a door." width="100%">

<table align="center">
  <tr>
    <td align="center" width="260"><h3>99.3%</h3>average held-out success</td>
    <td align="center" width="260"><h3>55 tasks</h3>from 9 benchmarks, in simulation</td>
    <td align="center" width="260"><h3>500 scenes</h3>held out for every task</td>
  </tr>
</table>

## 🚀 Quick start

**1. Hand it to your coding agent**

Open [Claude Code](https://docs.anthropic.com/en/docs/claude-code) (or any coding agent) in this repository and ask
```
Set up this repository and write a graph for MimicGen Coffee.
```
The agent follows [`AGENTS.md`](AGENTS.md). It installs the simulator, builds the workspace, runs the authoring agent and reports the held-out result.

**2. Or run it by hand**

```bash
bash setup/mimicgen.sh
envs/mimicgen/bin/python scripts/write.py --task mimicgen/mg1_coffee_d1 --out work/coffee
```

`envs/mimicgen/bin/python scripts/status.py work/coffee` prints where the run stands and the next command.

Needs Linux, an NVIDIA GPU, [uv](https://docs.astral.sh/uv/) and [Claude Code](https://docs.anthropic.com/en/docs/claude-code).

## 🔁 How it works

<a href="media/arise_harness_practice.mp4"><img src="media/arise_harness_practice.gif" alt="A robot arm practising placing a square nut on a peg until it succeeds" width="100%"></a>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="media/loop-dark.svg"><img src="media/loop-light.svg" alt="Write, run, diagnose, rewrite, until the program succeeds on held-out scenes" width="90%"></picture></p>

- **Write.** The agent gets an isolated workspace with the task, a measured briefing of the simulator, the program's tools and a catalog of skills. It writes a [Graph-as-Policy](https://graph-robots.github.io/gap/) program, a graph whose nodes are short Python scripts.
- **Run.** The program sees only calibrated RGB-D cameras and proprioception. A static check refuses any simulator access.
- **Diagnose and rewrite.** The agent studies each failure on development scenes and improves the program. Simulator state appears in these reports for debugging only.
- **Held-out check.** The finished program runs on held-out scenes it has never seen. The target is ≥97% success.

What a program sees, the debug reports and the package layout are in [`arise/README.md`](arise/README.md).

## 🧩 Tasks

**55 tasks, 99.3% average success.** One program per task, 500 held-out scenes each. All the code is in [`programs/`](programs/README.md).

<picture><source media="(prefers-color-scheme: dark)" srcset="media/wall-dark.webp"><img src="media/wall-light.webp" alt="55 robot tasks solved by code, each with its success rate on held-out scenes" width="100%"></picture>

| Benchmark | Tasks | Average held-out success |
|---|:---:|:---:|
| [**LIBERO-Long**](programs/README.md#libero-long) | 10 | **99.6%** |
| [**LIBERO-Goal**](programs/README.md#libero-goal) | 9 | **99.8%** |
| [**LIBERO-Spatial**](programs/README.md#libero-spatial) | 9 | **98.7%** |
| [**LIBERO-Object**](programs/README.md#libero-object) | 2 | **100.0%** |
| [**RoboTwin 2.0**](programs/README.md#robotwin-20) | 11 | **99.3%** |
| [**MimicGen**](programs/README.md#mimicgen) | 5 | **98.4%** |
| [**RoboSimStudio**](programs/README.md#robosimstudio) | 3 | **99.9%** |
| [**ManiSkill3**](programs/README.md#maniskill3) | 2 | **99.0%** |
| [**ALOHA sim**](programs/README.md#aloha-sim) | 1 | **100.0%** |
| [**Adroit**](programs/README.md#adroit) | 1 | **100.0%** |
| [**RoboDojo**](programs/README.md#robodojo) | 1 | **99.0%** |
| [**SimScale**](programs/README.md#simscale) | 1 | **100.0%** |

### ✅ Verify them yourself

```bash
bash setup/libero.sh && source envs/libero.env
$PY scripts/verify.py libero_long/t0 --episodes 20 --workers 4
```

Reruns the program on its recorded held-out scenes and compares the outcome scene by scene. The simulator setups in this repository cover 51 of the 55 programs.

### ✍️ Write a new one

`envs/<benchmark>/bin/python scripts/write.py --list` lists the tasks that an agent can start from. The *DexMimicGen*, *Adroit* and *RoboCasa* tasks are in [Agentic Data Curation](https://github.com/YolandaXZhu/agentic-data-curation).

## 📄 License

MIT (see [`LICENSE`](LICENSE)). The simulators keep their own licenses.
