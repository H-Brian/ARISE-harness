<h1><picture><source media="(prefers-color-scheme: dark)" srcset="media/hero-dark.svg"><img src="media/hero-light.svg" alt="ARISE Harness. No neural nets. No training. No human demos. Just code." width="100%"></picture></h1>

**ARISE Harness** is a recursive self-improvement harness for robot tasks. A coding agent writes a program for a robot task and refines it until it succeeds at a high success rate on held-out scenes (500 per task). The program that moves the robot is plain Python. Even perception is just code.

Part of the [Berkeley Agentic Robotics Toolkit](https://github.com/BerkeleyAutomation/Berkeley-Agentic-Robotics-Toolkit) and [Agentic Data Curation](https://github.com/YolandaXZhu/agentic-data-curation).

<a href="media/arise_harness_practice.mp4"><img src="media/arise_harness_practice.gif" alt="A robot arm practising placing a square nut on a peg until it succeeds" width="100%"></a>

<table align="center">
  <tr>
    <td align="center" width="260"><h3>99.4%</h3>average held-out success</td>
    <td align="center" width="260"><h3>21 tasks</h3>from 6 benchmarks, in simulation</td>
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

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="media/loop-dark.svg"><img src="media/loop-light.svg" alt="Write, run, diagnose, rewrite, until the program succeeds on held-out scenes" width="90%"></picture></p>

- **Write.** The agent gets an isolated workspace with the task, a measured briefing of the simulator, the program's tools and a catalog of skills. It writes a [Graph-as-Policy](https://graph-robots.github.io/gap/) program, a graph whose nodes are short Python scripts.
- **Run.** The program sees only calibrated RGB-D cameras and proprioception. A static check refuses any simulator access.
- **Diagnose and rewrite.** The agent studies each failure on development scenes and improves the program. Simulator state appears in these reports for debugging only.
- **Held-out check.** The finished program runs once on held-out scenes and is accepted at ≥97% success.

What a program sees, the debug reports and the package layout are in [`arise/README.md`](arise/README.md).

## 🧩 Tasks

Held-out success of one program per task, over 500 scenes each.

| Benchmark | Task | `--task` | Held-out success |
|---|---|---|:---:|
| **LIBERO**<br>`setup/libero.sh` | *LIBERO-Long 0*, both the alphabet soup and the tomato sauce in the basket | `libero/libero10_t0` | **100.0%** |
|  | *LIBERO-Long 1*, both the cream cheese box and the butter in the basket | `libero/libero10_t1` | **98.4%** |
|  | *LIBERO-Long 2*, turn on the stove and put the moka pot on it | `libero/libero10_t2` | **100.0%** |
|  | *LIBERO-Long 3*, black bowl in the bottom drawer, then close it | `libero/libero10_t3` | **99.6%** |
|  | *LIBERO-Long 4*, two mugs on two plates | `libero/libero10_t4` | **100.0%** |
|  | *LIBERO-Long 5*, book in the back compartment of the caddy | `libero/libero10_t5` | **100.0%** |
|  | *LIBERO-Long 6*, mug on the plate, chocolate pudding to its right | `libero/libero10_t6` | **98.4%** |
|  | *LIBERO-Long 7*, both the alphabet soup and the cream cheese box in the basket | `libero/libero10_t7` | **99.8%** |
|  | *LIBERO-Long 8*, both moka pots on the stove | `libero/libero10_t8` | **100.0%** |
|  | *LIBERO-Long 9*, mug in the microwave, then close it | `libero/libero10_t9` | **99.4%** |
| **MimicGen**<br>`setup/mimicgen.sh` | *MimicGen Coffee* | `mimicgen/mg1_coffee_d1` | **98.6%** |
|  | *MimicGen Kitchen* | `mimicgen/mg1_kitchen_d1` | **98.2%** |
|  | *MimicGen Three Piece Assembly* | `mimicgen/mg1_three_piece_assembly_d1` | **98.0%** |
| **RoboTwin 2.0**<br>`setup/robotwin.sh` | *RoboTwin Click Bell* | `robotwin/click_bell` | **100.0%** |
|  | *RoboTwin Move Can Pot* | `robotwin/move_can_pot` | **100.0%** |
|  | *RoboTwin Blocks Ranking Size* | `robotwin/blocks_ranking_size` | **99.6%** |
|  | *RoboTwin Pick Dual Bottles* | `robotwin/pick_dual_bottles` | **99.2%** |
|  | *RoboTwin Turn Switch* | `robotwin/turn_switch` | **98.6%** |
| **ALOHA sim**<br>`setup/aloha.sh` | *ALOHA Insertion* | `aloha/act_insertion` | **100.0%** |
| **ManiSkill3**<br>`setup/maniskill.sh` | *ManiSkill LiftPegUpright* | `maniskill/lift_peg_upright` | **99.4%** |
| **SimScale**<br>`setup/yamlab.sh` | *SimScale Put Pot on Cooktop* | `yamlab/put_pot_on_cooktop` | **100.0%** |

*robomimic Square* (`robomimic/square`, `setup/robomimic.sh`) is also included. The *DexMimicGen*, *Adroit* and *RoboCasa* tasks are in [Agentic Data Curation](https://github.com/YolandaXZhu/agentic-data-curation).

## 📄 License

MIT (see [`LICENSE`](LICENSE)). The simulators keep their own licenses.
