# Programs

The code of 55 robot programs written by coding agents, 99.3% average success on held-out scenes. Each one solves its task in simulation from calibrated RGB-D cameras and proprioception. None of them uses a neural network, a trained policy or a human demonstration at run time.

```
<benchmark>/<task>/
  workflow/       the program: workflow.json (the graph) and scripts/ (its Python nodes)
  task.json       the task: simulator, cameras, success check, horizon, held-out scenes
  heldout.json    the recorded held-out run: seed, success and steps of each of the 500 scenes
```

## Verify a program

```bash
bash setup/libero.sh && source envs/libero.env
$PY scripts/verify.py libero_long/t0 --episodes 20 --workers 4
```

It reruns the program on its recorded held-out scenes and prints the new success rate next to the recorded one, with every scene whose outcome differs. `--episodes 500` runs all of them, and `--list` lists the programs. The vision profile refuses any read of simulator state, so a program cannot see object poses.

`verify` in the tables marks the programs whose simulator this repository can set up. The scripts of the others are included for reading. The LIBERO, MimicGen, Adroit and RoboSimStudio programs run on a CPU alone, camera rendering included. A GPU makes them faster.

## LIBERO-Long

`bash setup/libero.sh`

| Program | Task | Held-out success | `verify` |
|---|---|:---:|:---:|
| [`libero_long/t0`](libero_long/t0/workflow) | Put both the alphabet soup and the tomato sauce in the basket. | **100.0%** (500/500) | ✓ |
| [`libero_long/t1`](libero_long/t1/workflow) | Put both the cream cheese box and the butter in the basket. | **98.4%** (492/500) | ✓ |
| [`libero_long/t2`](libero_long/t2/workflow) | Turn on the stove and put the moka pot on it. | **100.0%** (500/500) | ✓ |
| [`libero_long/t3`](libero_long/t3/workflow) | Put the black bowl in the bottom drawer of the cabinet and close it. | **99.6%** (498/500) | ✓ |
| [`libero_long/t4`](libero_long/t4/workflow) | Put the white mug on the left plate and put the yellow and white mug on the right plate. | **100.0%** (500/500) | ✓ |
| [`libero_long/t5`](libero_long/t5/workflow) | Pick up the book and place it in the back compartment of the caddy. | **100.0%** (500/500) | ✓ |
| [`libero_long/t6`](libero_long/t6/workflow) | Put the white mug on the plate and put the chocolate pudding to the right of the plate. | **98.4%** (492/500) | ✓ |
| [`libero_long/t7`](libero_long/t7/workflow) | Put both the alphabet soup and the cream cheese box in the basket. | **99.8%** (499/500) | ✓ |
| [`libero_long/t8`](libero_long/t8/workflow) | Put both moka pots on the stove. | **100.0%** (500/500) | ✓ |
| [`libero_long/t9`](libero_long/t9/workflow) | Put the yellow and white mug in the microwave and close it. | **99.4%** (497/500) | ✓ |

## LIBERO-Goal

`bash setup/libero.sh`

| Program | Task | Held-out success | `verify` |
|---|---|:---:|:---:|
| [`libero_goal/t0`](libero_goal/t0/workflow) | Open the middle drawer of the cabinet. | **99.8%** (499/500) | ✓ |
| [`libero_goal/t1`](libero_goal/t1/workflow) | Put the bowl on the stove. | **99.4%** (497/500) | ✓ |
| [`libero_goal/t2`](libero_goal/t2/workflow) | Put the wine bottle on top of the cabinet. | **100.0%** (500/500) | ✓ |
| [`libero_goal/t3`](libero_goal/t3/workflow) | Open the top drawer and put the bowl inside. | **99.0%** (495/500) | ✓ |
| [`libero_goal/t5`](libero_goal/t5/workflow) | Push the plate to the front of the stove. | **100.0%** (500/500) | ✓ |
| [`libero_goal/t6`](libero_goal/t6/workflow) | Put the cream cheese in the bowl. | **100.0%** (500/500) | ✓ |
| [`libero_goal/t7`](libero_goal/t7/workflow) | Turn on the stove. | **100.0%** (500/500) | ✓ |
| [`libero_goal/t8`](libero_goal/t8/workflow) | Put the bowl on the plate. | **100.0%** (500/500) | ✓ |
| [`libero_goal/t9`](libero_goal/t9/workflow) | Put the wine bottle on the rack. | **100.0%** (500/500) | ✓ |

## LIBERO-Spatial

`bash setup/libero.sh`

| Program | Task | Held-out success | `verify` |
|---|---|:---:|:---:|
| [`libero_spatial/t0`](libero_spatial/t0/workflow) | Pick up the black bowl between the plate and the ramekin and place it on the plate. | **94.6%** (473/500) | ✓ |
| [`libero_spatial/t1`](libero_spatial/t1/workflow) | Pick up the black bowl next to the ramekin and place it on the plate. | **100.0%** (500/500) | ✓ |
| [`libero_spatial/t2`](libero_spatial/t2/workflow) | Pick up the black bowl from table center and place it on the plate. | **99.0%** (495/500) | ✓ |
| [`libero_spatial/t3`](libero_spatial/t3/workflow) | Pick up the black bowl on the cookie box and place it on the plate. | **100.0%** (500/500) | ✓ |
| [`libero_spatial/t4`](libero_spatial/t4/workflow) | Pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate. | **99.6%** (498/500) | ✓ |
| [`libero_spatial/t5`](libero_spatial/t5/workflow) | Pick up the black bowl on the ramekin and place it on the plate. | **99.8%** (499/500) | ✓ |
| [`libero_spatial/t6`](libero_spatial/t6/workflow) | Pick up the black bowl next to the cookie box and place it on the plate. | **100.0%** (500/500) | ✓ |
| [`libero_spatial/t8`](libero_spatial/t8/workflow) | Pick up the black bowl next to the plate and place it on the plate. | **95.6%** (478/500) | ✓ |
| [`libero_spatial/t9`](libero_spatial/t9/workflow) | Pick up the black bowl on the wooden cabinet and place it on the plate. | **100.0%** (500/500) | ✓ |

## LIBERO-Object

`bash setup/libero.sh`

| Program | Task | Held-out success | `verify` |
|---|---|:---:|:---:|
| [`libero_object/t7`](libero_object/t7/workflow) | Pick up the milk and place it in the basket. | **100.0%** (500/500) | ✓ |
| [`libero_object/t8`](libero_object/t8/workflow) | Pick up the chocolate pudding and place it in the basket. | **100.0%** (500/500) | ✓ |

## RoboTwin 2.0

`bash setup/robotwin.sh`

| Program | Task | Held-out success | `verify` |
|---|---|:---:|:---:|
| [`robotwin/adjust_bottle`](robotwin/adjust_bottle/workflow) | Pick up the lying bottle and lift it head-up. | **99.0%** (495/500) | ✓ |
| [`robotwin/blocks_ranking_size`](robotwin/blocks_ranking_size/workflow) | Arrange three blocks in a row from largest to smallest. | **99.6%** (498/500) | ✓ |
| [`robotwin/click_bell`](robotwin/click_bell/workflow) | Press the bell. | **100.0%** (500/500) | ✓ |
| [`robotwin/handover_block`](robotwin/handover_block/workflow) | Hand the red block from the left arm to the right arm and place it on the target. | **99.8%** (499/500) | ✓ |
| [`robotwin/move_can_pot`](robotwin/move_can_pot/workflow) | Move the sauce can next to the pot. | **100.0%** (500/500) | ✓ |
| [`robotwin/move_pillbottle_pad`](robotwin/move_pillbottle_pad/workflow) | Move the pill bottle onto the blue pad. | **99.8%** (499/500) | ✓ |
| [`robotwin/pick_dual_bottles`](robotwin/pick_dual_bottles/workflow) | Pick up both bottles and hold them up. | **99.2%** (496/500) | ✓ |
| [`robotwin/place_bread_basket`](robotwin/place_bread_basket/workflow) | Put the bread into the basket. | **96.8%** (484/500) | ✓ |
| [`robotwin/place_mouse_pad`](robotwin/place_mouse_pad/workflow) | Place the computer mouse on the mouse pad, aligned with it. | **99.4%** (497/500) | ✓ |
| [`robotwin/stamp_seal`](robotwin/stamp_seal/workflow) | Pick up the seal and stamp it on the coloured target square. | **99.8%** (499/500) | ✓ |
| [`robotwin/turn_switch`](robotwin/turn_switch/workflow) | Flip the switch. | **98.6%** (493/500) | ✓ |

## MimicGen

`bash setup/mimicgen.sh`

| Program | Task | Held-out success | `verify` |
|---|---|:---:|:---:|
| [`mimicgen/coffee_d1`](mimicgen/coffee_d1/workflow) | Put the coffee pod into the coffee machine and close the lid. | **98.6%** (493/500) | ✓ |
| [`mimicgen/kitchen_d1`](mimicgen/kitchen_d1/workflow) | Cook a piece of bread in a pot on the stove and serve it. | **98.2%** (491/500) | ✓ |
| [`mimicgen/mug_cleanup_d1`](mimicgen/mug_cleanup_d1/workflow) | Open the drawer, put the mug in the drawer, and close the drawer. | **99.0%** (495/500) | ✓ |
| [`mimicgen/square_d1`](mimicgen/square_d1/workflow) | Fit the square nut over the peg. | **98.4%** (492/500) | ✓ |
| [`mimicgen/three_piece_assembly_d1`](mimicgen/three_piece_assembly_d1/workflow) | Assemble three pieces: insert piece 1 into the base, then put piece 2 on top of piece 1. | **98.0%** (490/500) | ✓ |

## RoboSimStudio

| Program | Task | Held-out success | `verify` |
|---|---|:---:|:---:|
| [`robosimstudio/scissor_hang`](robosimstudio/scissor_hang/workflow) | Hang the scissors on the hook. | **100.0%** (500/500) |  |
| [`robosimstudio/tape_handover`](robosimstudio/tape_handover/workflow) | Pick up the tape roll with the left arm, hand it over to the right arm, put it in the top drawer and close the drawer. | **100.0%** (500/500) |  |
| [`robosimstudio/tape_in_drawer`](robosimstudio/tape_in_drawer/workflow) | Put the tape roll in the top drawer and close the drawer. | **99.8%** (499/500) |  |

## ManiSkill3

`bash setup/maniskill.sh`

| Program | Task | Held-out success | `verify` |
|---|---|:---:|:---:|
| [`maniskill/lift_peg_upright`](maniskill/lift_peg_upright/workflow) | Pick up the red and blue peg lying on the table and stand it upright on one end on the table. | **99.4%** (497/500) | ✓ |
| [`maniskill/peg_insertion_side`](maniskill/peg_insertion_side/workflow) | Pick up the orange-white peg lying on the table and insert its orange end sideways into the hole of the box. | **98.6%** (493/500) | ✓ |

## ALOHA sim

`bash setup/aloha.sh`

| Program | Task | Held-out success | `verify` |
|---|---|:---:|:---:|
| [`aloha/insertion`](aloha/insertion/workflow) | Pick up the peg and the socket with two arms and insert the peg. | **100.0%** (500/500) | ✓ |

## Adroit

`bash setup/adroit.sh`

| Program | Task | Held-out success | `verify` |
|---|---|:---:|:---:|
| [`adroit/door`](adroit/door/workflow) | Turn the latch handle and open the door with a 24-joint dexterous hand. | **100.0%** (500/500) | ✓ |

The program uses one camera of the original scene (`vil_camera`). Only the position of the door varies between scenes, and the rendered depth has no noise.

## RoboDojo

| Program | Task | Held-out success | `verify` |
|---|---|:---:|:---:|
| [`robodojo/stack_bowls`](robodojo/stack_bowls/workflow) | Stack the three bowls together. | **99.0%** (495/500) |  |

## SimScale

`bash setup/yamlab.sh`

| Program | Task | Held-out success | `verify` |
|---|---|:---:|:---:|
| [`yamlab/put_pot_on_cooktop`](yamlab/put_pot_on_cooktop/workflow) | Put the pot on the cooktop. | **100.0%** (500/500) | ✓ |

## Notes

- All 55 programs were rerun on 20 of their held-out scenes. 1,092 of 1,100 scenes succeeded (99.3%), and every outcome matched the recorded one. RoboSimStudio and RoboDojo ran in their original harness. Motion planning is not exactly repeatable, so a single scene can differ between runs.
- Each program was written on development scenes and evaluated on 500 separate held-out scenes. For a few tasks the program was revised after a held-out run and evaluated again on new scenes. The table reports the final run.
- Unused helper scripts, debug snapshots and logging of simulator state are left out of this copy. The control code is unchanged.
- `robotwin/place_bread_basket` keeps a pass counter in a temporary file and runs under the wider profile. It reads no simulator state.
