# Enlight L simulation: overview

This document describes the code in this repository component by component: what each part is, how to run it,
how it was checked, what was measured, and its known limitations. Everything described here runs in simulation or
on recorded data.

Contents:

1. [Terms](#1-terms)
2. [Layout, environments and setup](#2-layout-environments-and-setup)
3. [Robot model: Enlight L + Grav](#3-robot-model-enlight-l--grav)
4. [Cells](#4-cells)
5. [Tasks and cameras](#5-tasks-and-cameras)
6. [Analytical generator](#6-analytical-generator)
7. [Recordings and quality checks](#7-recordings-and-quality-checks)
8. [PPO](#8-ppo)
9. [Diffusion Policy](#9-diffusion-policy)
10. [Case gallery](#10-case-gallery)
11. [The bridge](#11-the-bridge)
12. [The simulated DROID robot and the arm swap](#12-the-simulated-droid-robot-and-the-arm-swap)
13. [Open-loop checks of the models on recorded episodes](#13-open-loop-checks-of-the-models-on-recorded-episodes)
14. [Replays of recorded episodes and geometry](#14-replays-of-recorded-episodes-and-geometry)
15. [Tests](#15-tests)
16. [Known limitations](#16-known-limitations)

## 1. Terms

- **ManiSkill 3**: the robot simulator used here (SAPIEN renderer, PhysX physics), version 3.0.1 at commit 62ff3a5.
- **Agent**: a robot model in ManiSkill, with its articulation, controllers and attached cameras.
- **Control mode**: how an action becomes joint targets, for example `pd_joint_pos` (absolute joint targets) or
  `pd_ee_pose` (an absolute tool pose, solved by inverse kinematics).
- **Tool frame `grav_tcp`, tool, TCP**: the grasp centre between the pads of the Grav gripper.
- **Pad gap**: the distance between the Grav's two pads, in metres (0 to 0.100).
- **Step**: one control step of 1/15 s. All tasks run at 15 Hz.
- **Episode, seed**: one run of a task from a reset. The seed fixes everything that the reset randomises.
- **success_once**: the fraction of episodes in which the task's success test held at some step.
  **Success at the end**: the fraction in which it held at the last step.
- **Wilson interval**: a 95% confidence interval of a success fraction, written [low, high].
- **Bootstrap interval**: a 95% interval obtained by resampling episodes or seeds with replacement.
- **CPU and GPU backend**: ManiSkill's two physics backends. The GPU backend steps many environments in parallel.
- **YCB objects**: household objects of the YCB object set, as packaged by ManiSkill (for example 024_bowl,
  005_tomato_soup_can).
- **Action chunk, open-loop horizon**: a model returns a chunk of actions for the steps that follow; its client
  executes the first few of them (the open-loop horizon) before it sends the following request.
- **Open loop, closed loop**: in an open-loop check a model's predictions are compared with a recording and move
  nothing; in closed loop the actions are executed and each observation results from the previous actions.
- **Grasp centre, tip**: the point between a gripper's pads; for DROID's Franka it lies at a fixed offset from the
  flange `panda_link8`. Comparisons "in tip space" compare grasp-centre positions and rotations.

## 2. Layout, environments and setup

| folder | content |
|---|---|
| `datagen/agents/` | the robot model (section 3) |
| `datagen/tasks/` | the `pedestal` cell and the tasks (sections 4, 5) |
| `datagen/motionplanning/`, `datagen/generators/` | the analytical generator (section 6) |
| `datagen/dataset/`, `datagen/scripts/` | recordings, render cache, checks and statistics (sections 3 to 7) |
| `datagen/rl/` | PPO (section 8) |
| `datagen/dp/` | Diffusion Policy (section 9) |
| `datagen/gallery/` | case-gallery tooling (section 10) |
| `bridge/` | the bridge between policies of other robots and the Enlight, and the checks and replays on recorded episodes (sections 11, 13, 14) |
| `datagen/armswap/` | the simulated DROID robot, the `table_pad` cell and the arm-swap experiment (sections 4, 12) |
| `datagen/configs/`, `bridge/configs/` | parameters, cameras, cells, alignment, safety envelopes |
| `setup/` | environment, download and asset-generation scripts |
| `docs/LABELS.md` | label cards of the four models that the bridge wraps |

`env.sh` sets every location the code reads. `DATA_ROOT` holds everything that is not part of the repository
(environments, third-party checkouts, assets, checkpoints, recordings, logs); by default it is `data/` inside the
repository. `DG = $DATA_ROOT/datagen`. Commands below are run from the repository root after `source env.sh`;
`$DG_PY` is the Python of the simulation environment, and `taskset -c $DATAGEN_CPUS` limits a command to a CPU list.

Six Python environments, each built by a script in `setup/` with pinned versions:

| environment | built by | content |
|---|---|---|
| simulation, `$DG/envs/ms3` | `setup/setup_sim_env.sh` | Python 3.11, ManiSkill 3.0.1 at 62ff3a5, torch 2.9.1; every other package pinned by `setup/sim_constraints.txt` |
| bridge, `$DATA_ROOT/envs/bridge` | `setup/setup_model_envs.sh` | Python 3.12, numpy 1.26.4, scipy 1.17.1, openpi-client at 215abfb, pytest 9.2.0 and the other pins in the script |
| openpi, `$DATA_ROOT/envs/openpi` | `setup/setup_model_envs.sh` | openpi at commit 215abfb, installed from its lock file (`uv sync --frozen`); runs the servers of the two openpi checkpoints |
| droid_data, `$DATA_ROOT/envs/droid_data` | `setup/setup_model_envs.sh` | Python 3.11, tensorflow-cpu 2.15.0, tensorflow-datasets 4.9.9; converts droid_100 |
| lap, `$DATA_ROOT/envs/lap` | `setup/setup_model_envs.sh` | LAP at commit 3958d14 with its openpi submodule at 3e0325a, resolved by uv from LAP's `pyproject.toml` with the version fixes listed in the script (Python 3.11, jax 0.5.3, torch 2.7.1, transformers 4.53.2, tensorflow-cpu 2.15.0); runs the LAP-3B server and `bridge/scripts/lap_label_parity.py` |
| openvla, `$DATA_ROOT/envs/openvla` | `setup/setup_openvla_env.sh` | Python 3.10, OpenVLA at commit c8f03f4, torch 2.9.1, transformers 4.40.1, timm 0.9.10, tensorflow-cpu 2.15.0, dlimp at 040105d; runs the openvla-7b server, the BridgeData V2 extraction and `bridge/tests/test_openvla_wrapper.py` |

`setup/fetch_and_generate.sh` clones `flexiv_description` at commit 4345ffd, downloads ManiSkill's YCB objects and
Robotiq 2F-85 asset, and generates the robot assets. `setup/fetch_models_and_data.sh` downloads the two openpi
checkpoints (about 12.4 GB each), LAP-3B (about 12.4 GB), openvla-7b (15.1 GB), the droid_100 sample of DROID (about
2.2 GB) and a sample of BridgeData V2 (161 episodes, 376 MB); it converts droid_100 to one compressed numpy file per
episode and extracts the BridgeData V2 sample with OpenVLA's own label code. Downloads from Google Cloud Storage are
checked against the MD5 checksums the service stores, every file of openvla-7b against the hub's hash, and LAP-3B's
normalisation statistics against a SHA-256 in the script. `setup/fetch_cited_sources.sh` fetches, at pinned commits,
the repositories that `docs/LABELS.md` cites and no other script fetches (DROID, bridge_data_robot and two Interbotix
repositories).

## 3. Robot model: Enlight L + Grav

**What it is.** The ManiSkill agent `enlight_l_grav` (`datagen/agents/enlight.py`, `grav.py`, `controllers.py`): the
Enlight L arm with seven joints and the Grav gripper. `datagen/scripts/make_enlight_assets.py` generates its URDF,
SRDF and mesh copies from `flexiv_description` at commit 4345ffd and lists every change to the upstream file;
`bridge/scripts/make_enlight_urdf.py` generates the URDFs that the bridge's kinematics read.

Arm:
- Joint limits: commands and inverse kinematics use soft limits of ±6.2832 rad or ±2.0944 rad per joint. The
  articulation keeps the URDF limits (±6.3705 and ±2.1817 rad), and the drive force limits are the URDF efforts
  (100 Nm on J1–J4, 21 Nm on J5–J7).
- Joint drives: stiffness 4000, damping 250.
- Control modes: `pd_joint_pos`, `pd_joint_delta_pos`, `pd_ee_delta_pose` and `pd_ee_pose`, all on `grav_tcp`, and
  `pd_ee_delta_pose_envelope` for PPO: a tool-pose change relative to the measured pose, at most 15 mm and 0.06 rad
  per step, turned into a joint target by damped least-squares inverse kinematics.
- Rates: 15 Hz control, 120 Hz physics (8 sub-steps), PhysX TGS solver with 30 position iterations.

Grav:
- Command and state are the pad gap in metres, 0 to 0.100, converted to and from the knuckle angle θ with the
  linkage relation pad gap = 0.01808 + 0.116 sin θ m.
- One width command drives both outer knuckles to a common target, which moves at 0.05 m/s. In force mode the
  target leads the measured angle by a band that limits each pad to 20 N. The parallelograms of the linkage are
  closed by point constraints. Pad friction is 2.0.

**How to run.**
```bash
bash setup/fetch_and_generate.sh                            # generates the assets
$DG_PY datagen/scripts/check_toolchain.py                   # simulator, rendering and mplib
$DG_PY datagen/scripts/check_robot.py --parts abcd          # the checks below
```

**How it was checked.** `datagen/scripts/check_robot.py` (`$DG_LOGS/robot_checks/robot_checks.json`):

| check | criterion | measured |
|---|---|---|
| flange position at two reference joint vectors | within 1 mm | 0.0002 mm and 0.0269 mm |
| joint limits and efforts | equal to the URDF | equal |
| agent kinematics against the bridge's kinematic model of the Enlight, 200 joint vectors | | largest error 0.0005 mm, 0.036° |
| pad gap at commanded widths of 0, 25, 50, 60, 75 and 100 mm | within 1 mm | largest difference 0.164 mm; the gripper's width reading against the pad gap 0.0083 mm |
| grasp and hold: a 4 cm cube and a 66 mm cylinder grasped, lifted 0.15 m, held 2 s and moved sideways at 0.25 m/s without slipping | at least 95% | CPU backend 100/100 each; GPU backend 1024/1024 each |
| 5 cm steps of the `pd_ee_pose` target, 30 steps | within 2 mm in under 0.5 s, overshoot under 5% | settled after at most 0.200 s (median 0.183 s); overshoot at most 0.016% |

The equivalent first-order lag of the arm, fitted on the control steps as y[k] = 1 − (1 − α)^k, is α = 0.651 per step
(0.609–0.676 over the 30 steps); a separate fit of y = 1 − exp(−t/τ) to the same responses gives a time constant τ of
66.4 ms. The GPU backend gives the same values within 0.001.

`datagen/scripts/check_toolchain.py` checks that the GPU backend steps a built-in task, that off-screen rendering
returns non-empty images on both backends, and that mplib (the motion-planning library) imports.

**EnlightPickCube-v1** (`datagen/tasks/pick_cube.py`) is ManiSkill's PickCube-v1 with this robot, its work area fitted
to the Enlight's reach. Two checks of the agent use it: the motion-planning solver of `datagen/motionplanning/` solves
99 of 100 episodes (`datagen/scripts/check_pick_cube_planner.py`), and PPO trained on its state for 24.93M steps
reached a success_once of 0.973 in its final evaluation (1000 environments run in parallel).

**Limitations.**
- The arm is a joint-space PD controller with the gains above.
- The Grav's speed (0.05 m/s) and force (20 N per pad) are configuration values. Finger dynamics, force control and
  the pad material are not modelled beyond them.
- There is no payload model, no cable, no joint friction and no measurement noise. Object and contact parameters
  are the simulator's defaults, except pad friction.
- Under a 20 N grip the closed Grav linkage opens by 0.17 mm at the 30 solver iterations used here (0.46 mm at
  ManiSkill's default of 15).

## 4. Cells

A cell is the fixed scene around the robot: table, robot base and safety envelope. The **safety envelope**
(`bridge/core/safety.py`) clamps every tool command to a workspace box, to at most 0.03 m and 0.15 rad per command,
and to 0.25 m/s and 1.0 rad/s, and counts every clamp.

**`pedestal`** (`datagen/tasks/common.py`, `datagen/configs/params.yaml`).
- The table top is at world z = 0. The Enlight's base stands on a box of 0.20 × 0.20 × 0.15 m, at world
  (−0.465, 0, 0.15) m: 0.15 m closer to the work area than ManiSkill's Panda position (x = −0.615 m).
- Safety envelope `bridge/configs/safety_cell.yaml`: the tool stays at least 0.02 m above the table top.
- The contact-force limit (below) is off.
- The tasks of section 5, the analytical generator, the recordings, PPO, the Diffusion Policy runs and the case
  gallery use this cell.

**`table_pad`** (`datagen/armswap/cell.py`, `datagen/configs/armswap_cell.yaml`).
- The table top is at z = 0. A virtual Franka's base stands on the table at ManiSkill's Panda position, world
  (−0.615, 0, 0).
- The Enlight stands on a pad of 0.18 × 0.18 × 0.015 m, its base at (0.175, 0, 0.015) m from the Franka's base.
- Safety envelope `bridge/configs/safety_table_pad.yaml`: the tool stays at least 0.02 m above the table top.
- The contact-force limit (20 N) is on for both robots.
- The arm-swap experiment of section 12 uses this cell.

**Contact-force limit** (`datagen/armswap/force_limit.py`). An admittance rule on the commanded tool target, run at
every physics sub-step (120 Hz) inside the arm's joint controller, for both robots.
- F = the net contact force that the scene exerts on the robot's links, base links excluded. A held object squeezed
  between the pads adds nothing.
- When |F| exceeds 18 N (0.9 × 20 N), the tool target is shifted along F (gain 0.004 m/(N s) at the Enlight's joint
  stiffness, scaled for the Franka's). Below 16 N the shift relaxes back to zero.

**How it was checked** (`$DG_PY -m datagen.armswap.check_cell --part a|b`, `$DATA_ROOT/eval/armswap/check_cell.json`):
- Press test, both robots: the tool commanded 5 cm into the table and into a bowl's rim at 0.15 m/s. The steady
  force (mean over the last 1 s of a 2 s press) was 17.0–18.9 N; the first-impact peaks were 81.6–202.7 N; the bowl's
  top speed was 0.445 m/s (Enlight) and 0.487 m/s (Franka). On the Franka pressing the rim, the force within that last
  second reached 26.8 N at its maximum.
- Free-space tracking of the Enlight with the limit on: settle time median 0.192 s, maximum 0.200 s; α 0.656 per
  step; time constant 65.9 ms.
- The analytical generator, run in this cell with the limit on (`datagen/armswap/expert.py`), succeeded on 100 of
  100 seeds per task (40,000,000–40,000,099).

## 5. Tasks and cameras

Every episode starts with the tool pointing down at (0.40, 0, 0.15) m in the robot's base frame, 0.30 m above the
table, with each joint perturbed by up to ±0.02 rad. Each task has a success test, a dense reward for reinforcement
learning, and a language instruction drawn from a few templates (for example "close the open drawer", "drop the red
cube into the bowl").

**EnlightPutInBowl-v1** (`datagen/tasks/put_in_bowl.py`, 200 steps).
- One object and a YCB bowl (024_bowl, 162 mm wide, 55 mm deep).
- Object levels:
  - L0: a 4 cm cube;
  - L1: 077_rubiks_cube, 061_foam_brick, 005_tomato_soup_can;
  - L2: the L1 objects plus 010_potted_meat_can, 007_tuna_fish_can, 014_lemon, 012_strawberry, 038_padlock,
    065-c_cups and 073-d_lego_duplo (ten YCB objects).
- The object and the bowl are placed uniformly in base x 0.32–0.50 m and y −0.16 to 0.16 m, at least the bowl's rim
  radius + the object's radius + 2 cm apart. Randomised per episode: object identity, position and yaw, bowl
  position, initial joints, camera jitter and instruction.
- Success, held for 5 consecutive steps: the object rests in the bowl; the gripper is open (pad gap at least the
  object's smallest width + 10 mm) and clear of it (no contact, tool at least 3 cm above it); the robot is still
  (every joint at most 0.2 rad/s).

**EnlightCloseDrawer-v1** (`datagen/tasks/close_drawer.py`, 120 steps).
- A cabinet built per episode: a body and one drawer on a prismatic joint, with a bar handle. Width 0.24–0.34 m,
  height 0.10–0.14 m, depth 0.26–0.32 m; initial opening 5–20 cm; the front faces the robot within ±20°.
- The push stroke lies inside the safety envelope and inside the band 0.31–0.55 m from the base axis at handle
  height.
- Success, held for 5 steps: the drawer is within 1 cm of closed and the robot is still.

**Cameras** (`datagen/configs/cameras.yaml`), both 320 × 180, intrinsics and extrinsics stored with every episode:
- `exterior`: eye (0.30, −0.50, 0.45) m, looking at (−0.10, 0, 0.02) m in the world frame, vertical field of view
  42°, moved per episode by up to 3 cm and 3°;
- `wrist`: on the gripper base link `grav_base_link`, eye (0.075, 0, 0.045) m, looking at (0, 0, 0.22) m, vertical
  field of view 58°.

**How to run.**
```bash
$DG_PY datagen/scripts/check_resets.py --task drawer --n 2000
$DG_PY datagen/scripts/check_resets.py --task bowl --level L2 --n 2000
```

**How it was checked.**
- `datagen/scripts/check_resets.py`: of 2000 sampled resets per task, the fraction that start without
  interpenetration and have collision-free inverse-kinematics solutions inside the joint and workspace limits for the
  poses the task needs (pre-grasp, grasp, above the bowl; the drawer front): close drawer 1.0000, put in bowl at L2
  1.0000, put in bowl at L0 0.9940.
- `datagen/tests/test_tasks.py` puts the simulation into success and near-miss states and checks the answers of the
  success tests.

## 6. Analytical generator

**What it is.** `datagen/generators/analytical.py` with `datagen/motionplanning/`. Way-points come from the
simulator's true poses: grasps from the object's oriented bounding box, the push point from the drawer's handle. mplib
solves inverse kinematics and motion planning on the robot's motion-planning URDF with the soft joint limits, and the result
is executed in `pd_joint_pos`. Approach height, speed and way-points vary per episode, always inside the safety
envelope. An episode is **kept** when the success test holds at its last step, no command was clamped by the safety
envelope, and every joint stayed inside the soft limits. Every other episode gets a failure class (no inverse
kinematics, motion planning failed, slip, missed placement, time-out, limit violation).

**How to run.**
```bash
taskset -c $DATAGEN_CPUS $DG_PY datagen/scripts/gen_analytical.py --task drawer --seeds 0:1300 --num-procs 3 --name drawer
taskset -c $DATAGEN_CPUS $DG_PY datagen/scripts/gen_analytical.py --task bowl --level L2 --seeds 0:1300 --num-procs 7 --name bowl_L2
taskset -c $DATAGEN_CPUS $DG_PY datagen/scripts/gen_analytical.py --task bowl --level L0 --seeds 0:1300 --num-procs 6 --name bowl_L0
```
Process i of P runs every P-th seed, in order, in one environment. The process counts above are those of the runs
measured below; the case gallery (section 10) repeats their episodes in the same processes and order.
Output: a recording per set under `$DG_TRAJ/analytical/<task id>/` and a summary in `$DG_LOGS/analytical/`.

**What was measured** (pedestal cell):

| set | seeds | kept | failure classes | length, mean / max (steps) |
|---|---|---|---|---|
| close drawer | 0–499 | 495 of 500 (0.990) | missed placement 1, time-out 4 | |
| close drawer | 0–1299 | 1294 of 1300 (0.995) | missed placement 1, time-out 5 | 68.3 / 97 |
| put in bowl, L2 (ten YCB objects) | 0–499 | 490 of 500 (0.980) | missed placement 1, time-out 9 | |
| put in bowl, L2 (ten YCB objects) | 0–1299 | 1281 of 1300 (0.985) | missed placement 3, time-out 16 | 133.0 / 167 |
| put in bowl, L0 (cube) | 0–499 | 496 of 500 (0.992) | time-out 4 | |
| put in bowl, L0 (cube) | 0–1299 | 1294 of 1300 (0.995) | time-out 6 | 122.9 / 159 |

No episode failed for missing inverse kinematics, failed motion planning, a slip or a limit violation. Each of the ten L2
objects appears among the kept episodes.

## 7. Recordings and quality checks

**What it is.** The lossless **recording** of a set (the scripts' `--master` file) is the sequence of simulator states
of every kept episode plus the commands logged during the episode (HDF5, ManiSkill's trajectory format). Images are produced from it by
restoring each state and rendering, so no generator has to run again. The **render cache**
(`datagen/dataset/render_cache.py`) holds, per episode, both cameras' images (180 × 320 RGB), the robot state
(tool pose, pad gap, joint positions and velocities), the commands, the instruction, and per-episode metadata
(generator, task, object, seed, code commit, success, length, camera intrinsics and extrinsics, control rate). Poses
are in the Enlight's base frame, tool frame `grav_tcp`; the gripper value is the pad gap in metres.

Sets in the pedestal cell (a set is the first 1000 kept episodes by seed of its recording; the Diffusion Policy runs
use the first 500):

| set | generator | task | kept episodes in the recording |
|---|---|---|---|
| analytical_drawer | analytical | close drawer | 1294 |
| analytical_bowl_L2 | analytical | put in bowl, L2 | 1281 |
| analytical_bowl_L0 | analytical | put in bowl, L0 | 1294 |
| rl_drawer | PPO roll-outs (section 8) | close drawer | 1063 |

The Diffusion Policy runs (section 9) train on the first 500 episodes of analytical_drawer and analytical_bowl_L0,
and PPO in the put-in-bowl task takes half of its training resets from states of analytical_bowl_L0 (section 8).

**How to run.**
```bash
taskset -c $DATAGEN_CPUS $DG_PY datagen/dataset/render_cache.py --master $DG_TRAJ/analytical/EnlightCloseDrawer-v1/drawer.h5 --name analytical_drawer --n 1000
taskset -c $DATAGEN_CPUS $DG_PY datagen/scripts/check_replay.py --name analytical_drawer
taskset -c $DATAGEN_CPUS $DG_PY datagen/scripts/dataset_stats.py --master $DG_TRAJ/analytical/EnlightCloseDrawer-v1/drawer.h5 --name analytical_drawer --n 1000
```

**How it was checked.** `datagen/scripts/check_replay.py` replays every episode of a set: a fresh environment, reset
with the recorded seed, executes the recorded actions, and every simulator state is compared with the recorded one.
It was run on analytical_drawer, analytical_bowl_L2 and rl_drawer, not on analytical_bowl_L0. In each of the three,
1000 of 1000 episodes replay exactly (largest state difference 0), and all 1000 satisfy the success test at their
last step.

**What was measured.** `datagen/scripts/dataset_stats.py`, median [5th percentile, 95th percentile]; spread = standard
deviation / interquartile range over the episodes:

| set | length (steps) | smoothness (mm/step²) | spread of the grasp or contact pose in the object's frame |
|---|---|---|---|
| analytical_bowl_L0 | 122 [108, 142] | 2.74 [2.44, 3.12] | x 0.0/0.0, y 0.0/0.1, z 0.0/0.0 mm, tilt 0.0/0.0°, yaw 2.3/3.9° |
| analytical_bowl_L2 | 133 [116, 153] | 2.74 [2.34, 3.12] | x 2.0/0.3, y 2.8/0.3, z 2.7/0.3 mm, tilt 0.0/0.0°, yaw 61.9/120.5° |
| analytical_drawer | 68 [53, 85] | 2.70 [2.32, 3.08] | x 0.1/0.1, y 0.0/0.0, z 1.8/3.0 mm, tilt 0.0/0.0° |
| rl_drawer | 43 [35, 49] | 5.95 [4.37, 6.31] | x 10.3/15.3, y 45.2/38.7, z 6.4/8.9 mm, tilt 5.0/6.3° |

Smoothness of an episode is the 95th percentile of the absolute second difference of the commanded tool position.
The grasp pose is taken at the first step at which the object is 1 cm above its starting height, the contact pose at
the first step at which the drawer has closed by 2 mm. Grasp yaw is folded by the object's symmetry (90° for the
cube, 180° otherwise).

**Limitations.**
- The analytical sets approach every object of a kind in nearly the same way: their grasp and contact poses vary by
  0–3 mm and 0° of tilt.
- In rl_drawer the reached tool positions follow the commanded ones less closely than the arm's first-order lag
  predicts: a lag fit over the set gives R² 0.755 (α 0.625), against R² 0.9998 for the analytical sets.

## 8. PPO

**What it is.** `datagen/rl/ppo.py`, ManiSkill's PPO example with a few changes (its header names the source and lists
them), trained on the task's privileged state (no images) on the GPU backend, in the control mode
`pd_ee_delta_pose_envelope`. The reward penalises action changes and joint speed; in the bowl task it requires
releasing the object and moving clear of it. The bowl task has two versions of this reward (`reward_version`, default
2). With version 1, letting go of the object over the bowl loses the grasp and carry credit until the object lands;
version 2 keeps that credit while the object is over the bowl and adds up to +1 for opening the gripper there.
Training proceeds in iterations of 102,400 environment steps. At iterations 1, 26, 51, … (every 2.56M steps) the
policy is evaluated on fresh task resets and saved as checkpoint n, n being the iteration, after (n − 1) × 102,400
steps; a run started from another run's checkpoint counts its steps and checkpoints from its own start.
`datagen/rl/eval_policy.py` evaluates a checkpoint on fresh task resets with the deterministic policy (the mean
action). The checkpoint evaluated for a run is the saved checkpoint with the highest periodic evaluation, and of
tied checkpoints the one saved last (`datagen/scripts/select_ckpt.py`).
`datagen/rl/rollout.py` rolls a policy out on the CPU backend and keeps an episode only if it passes, in order:
success, the safety envelope, the soft joint limits, no self-collision, and a smoothness bound. The bound is twice the
99th percentile of the analytical drawer set's smoothness (2 × 3.174 = 6.348 mm/step²;
`datagen/scripts/smoothness_bound.py`).

**How to run.**
```bash
$DG_PY datagen/rl/eval_policy.py --env-id EnlightCloseDrawer-v1 --checkpoint <checkpoint> --n 2000 --out $DG_LOGS/ppo/eval_drawer.json
$DG_PY datagen/scripts/smoothness_bound.py --task drawer
taskset -c $DATAGEN_CPUS $DG_PY datagen/rl/rollout.py --task drawer --checkpoint <checkpoint> --seeds 0:26000 --num-procs 8 --name drawer --smoothness-bound $DG_LOGS/ppo/smoothness_bound_drawer.json
```
No checkpoint is part of this repository.

**What was measured** (pedestal cell):

| policy | training | evaluation, 2000 episodes | success_once | success at the end |
|---|---|---|---|---|
| close drawer | 8.49M steps from scratch; checkpoint 76 (0.9844 at 7.68M steps) | fresh seeds from 10,000,000 | 0.9935 [0.9889, 0.9962] | 0.748 |
| put in bowl, cube | 24.99M steps with reward version 2 and half of the training resets taken from states of the analytical cube demonstrations (`datagen/rl/demo_reset.py`), started from checkpoint 101 of an 11.47M-step run from scratch with reward version 1; checkpoint 126 | fresh seeds from 10,000,000 | 0.1065 [0.0937, 0.1208] | 0.046 |

- Close drawer: the evaluation runs all 120 steps; in a quarter of the episodes the success test no longer holds at
  the last step.
- Put in bowl: checkpoint 126 had the highest periodic training evaluation (0.1406, at 12.80M steps). The run from
  scratch reached at most 0.0078 in its periodic evaluations. The fraction of evaluation episodes in which each
  flag of the task held at some step (grasped: the flag `is_grasped`, ManiSkill's weaker grasp test, which section 10
  calls "pressed"; the case gallery's "held" is the task's stricter grasp test, `grasp_valid`):

  | grasped | object in the bowl | resting in the bowl | all success conditions at one step | success |
  |---|---|---|---|---|
  | 0.949 | 0.747 | 0.663 | 0.172 | 0.1065 |

  In 0.173 of the episodes (346) the object was, at some step, more than 0.5 m from the bowl horizontally or more than
  5 cm below the table top: the object or the bowl left the work area. One of the 346 succeeded at some step. In 261
  of them the bowl itself moved more than 0.5 m from its starting position (`datagen/rl/diag_work_area.py`). Over all
  2000 episodes the bowl's peak speed exceeded 1 m/s in 18.9%, while the tool's speed is capped at 0.25 m/s. In the
  step in which the bowl first moved faster than 1 m/s, or the step before, it touched the table in 90% of those
  episodes, the cube in 64%, the finger tips in 60% and the gripper base in 30%.

**Roll-outs of the close-drawer policy** (CPU backend, seeds 0–25,999):

| succeeded | after the envelope | after the joint limits | after self-collision | after smoothness = kept |
|---|---|---|---|---|
| 25,827 (0.9933) | 25,827 | 25,826 | 25,826 | 1,063 |

The smoothness of the successful roll-outs is 8.83 / 11.08 / 13.46 mm/step² (median / 90th / 99th percentile). At
other multiples of the analytical 99th percentile the filter keeps 15 (1×), 75 (1.5×), 1,063 (2×) and 17,089 (3×)
episodes. The kept episodes form the rl_drawer recording.

PPO on EnlightPickCube-v1 is described in section 3.

## 9. Diffusion Policy

**What it is.** Diffusion Policy trained from scratch on analytical demonstrations: `datagen/dp/train_state.py` (state
input) and `datagen/dp/train_rgbd.py` (image input: RGB without depth; the file keeps its upstream name), adapted
from ManiSkill's Diffusion Policy examples (headers name the sources); `datagen/dp/make_data.py` builds the training
file from a recording. The policies predict the commanded joint targets that the analytical generator logged, and
their actions are executed in `pd_joint_pos`.
- 500 demonstrations per task; observation horizon 2, prediction horizon 16, 8 actions executed per prediction.
- State input: 50,000 iterations, batch 1024, training seeds 1 and 2. Image input: both cameras at 160 × 90 plus
  24 robot-state values, 30,000 iterations, batch 256, training seed 1.
- Test: the final EMA weights on the same 200 fresh reset seeds per task (20,000,000–20,000,199).

**How to run.**
```bash
taskset -c $DATAGEN_CPUS $DG_PY datagen/dp/make_data.py --master $DG_TRAJ/analytical/EnlightCloseDrawer-v1/drawer.h5 --name analytical_drawer --n 500
taskset -c $DATAGEN_CPUS $DG_PY datagen/dp/oracle_replay.py --demo-path $DG_DATASETS/dp/analytical_drawer/n500.h5 --n 500
```

**What was measured** (pedestal cell; success_once [Wilson interval], success at the end in brackets):

| run | test episodes | success_once | success at the end |
|---|---|---|---|
| Diffusion Policy, state input, close drawer, training seed 1 | 200 | 1.000 [0.981, 1.000] | 0.990 |
| Diffusion Policy, state input, close drawer, training seed 2 | 200 | 1.000 [0.981, 1.000] | 0.990 |
| Diffusion Policy, state input, put in bowl (cube), training seed 1 | 200 | 0.855 [0.800, 0.897] | 0.065 |
| Diffusion Policy, state input, put in bowl (cube), training seed 2 | 200 | 0.565 [0.496, 0.632] | 0.025 |
| Diffusion Policy, image input, close drawer | 200 | 0.805 [0.745, 0.854] | 0.780 |
| Diffusion Policy, image input, put in bowl (cube) | 200 | 0.030 [0.014, 0.064] | 0.030 |

**How it was checked.** `datagen/dp/oracle_replay.py` executes each demonstration file's own labels open loop through
the same evaluation path: close drawer 1.000 [0.992, 1.000], put in bowl (cube) 1.000 [0.992, 1.000].

**Limitations.**
- In the put-in-bowl task, success at the end (0.065 and 0.025) is far below success_once: the demonstrations end at
  success, and the policies keep acting afterwards and undo it (section 10, class "success, undone by the end").
- The two training seeds of the state-input put-in-bowl policy differ by 0.29 in success_once.
- The image-input policy has no object state; in the put-in-bowl task it reached 0.030.

## 10. Case gallery

**What it is.** `datagen/gallery/`: tooling that runs a policy or generator again on its evaluation seeds with a
step logger (`collect_analytical.py`, `collect_ppo.py`, `collect_dp.py`, `collect_x1.py`, `steplog.py`,
`wrapper.py`), sorts every episode into one success or failure class by rules on the logged values (`classify.py`),
compares each repeated run with the evaluation it repeats and counts the classes (`summary.py`), counts how the
episodes of each class split by simple logged values without changing any class (`observations.py`), selects
episodes per class (`select.py`), renders a clip of each selected episode from its saved simulator states
(`render.py`), makes one still-image sheet per run (`sheets.py`), builds an HTML page of the runs with their clips and
a self-contained lite page with re-encoded clips (`page.py`), and checks the selection, the recomputed flags, the
pages and their clips (`checks.py`). The repeated evaluations give the same success values as the evaluations of
sections 6, 8 and 9.

A clip shows a third-person view (a render-only camera), the task's two cameras (for the image-input runs, the
policy's 160 × 90 images, rendered again from the restored states and enlarged twice without smoothing), live values,
and a timeline with one row per success condition and stage flag, filled at the steps at which it is true.

| ![A frame of a clip: put in bowl, analytical generator, seed 0, step 90](media/case-put-in-bowl-ycb-seed-0-step-90.png) | ![A frame of a clip: close drawer, analytical generator, seed 0, step 45](media/case-close-drawer-seed-0-step-45.png) |
|---|---|
| Put in bowl (ten YCB objects), analytical generator, seed 0, step 90 of 132 | Close drawer, analytical generator, seed 0, step 45 of 64 |

Clips (MP4, 15 frames per second, in `docs/media/`):
[analytical generator, put in bowl (ten YCB objects), seed 0](media/case-analytical-generator-put-in-bowl-ycb-seed-0.mp4);
[analytical generator, close drawer, seed 0](media/case-analytical-generator-close-drawer-seed-0.mp4);
[PPO, put in bowl (cube), seed 10000039, success, kept to the end](media/case-ppo-put-in-bowl-cube-seed-10000039.mp4);
[PPO, put in bowl (cube), seed 10000000, bowl-thrown](media/case-ppo-put-in-bowl-cube-seed-10000000.mp4);
[Diffusion Policy, image input, put in bowl (cube), seed 20000035, success, kept to the end](media/case-diffusion-policy-image-input-put-in-bowl-cube-seed-20000035.mp4).

**Classes**, first match wins, in this order (the rules read logged values only):

| task | class | rule |
|---|---|---|
| both | success, kept to the end | success at some step and at the last step |
| both | success, undone by the end | success at some step, not at the last step |
| put in bowl | bowl-thrown | no success; the object or the bowl left the work area (at some step the object more than 0.5 m from the bowl horizontally, or more than 5 cm below the table top), and the first body faster than 1 m/s was the bowl |
| put in bowl | object-thrown | the same, but the object was first faster than 1 m/s |
| put in bowl | left-slowly | left the work area, with neither body faster than 1 m/s up to then |
| put in bowl | no-grasp | never held, and the closed fingers never pressed on the object |
| put in bowl | bad-grasp | never held, but the fingers pressed on the object at some step |
| put in bowl | not-delivered | held at some step, never in the bowl, still held at the last step |
| put in bowl | dropped | held at some step, never in the bowl, not held at the last step |
| put in bowl | not-released | in the bowl only at steps at which it was held |
| put in bowl | not-resting | in the bowl while not held at some step, never at rest there while not held |
| put in bowl | not-cleared | at rest in the bowl while not held, but the gripper never clear of it at those steps |
| put in bowl | not-finished | at rest, not held and clear at some step, but never open, clear and still in one step |
| put in bowl | not-held | every condition true at some step, never for 5 consecutive steps |
| close drawer | no-contact | no robot link ever touched the drawer |
| close drawer | not-closed | touched it, never within 1 cm of closed |
| close drawer | not-still | within 1 cm of closed at some step, never closed and still for 5 consecutive steps |

"Held" is the task's grasp test (`grasp_valid`): both pads press on the object with at least 0.5 N, within 45° of
the closing direction, and the pad gap is at least 0.7 × the object's smallest width. "Pressed" is ManiSkill's
weaker grasp test (`is_grasped`: at least 0.5 N on both pads, within 85°).

**What was measured** (pedestal cell, contact-force limit off):

| run | episodes | success_once | success at the end | class counts |
|---|---|---|---|---|
| Analytical generator, close drawer | 500 | 0.990 | 0.990 | success, kept to the end 495; no-contact 4; not-closed 1 |
| Analytical generator, put in bowl (ten YCB objects) | 500 | 0.980 | 0.980 | success, kept to the end 490; left-slowly 4; no-grasp 2; not-delivered 3; dropped 1 |
| Analytical generator, put in bowl (cube) | 500 | 0.992 | 0.992 | success, kept to the end 496; left-slowly 4 |
| PPO, close drawer | 2000 | 0.9935 | 0.748 | success, kept to the end 1496; success, undone by the end 491; not-closed 10; not-still 3 |
| PPO, put in bowl (cube) | 2000 | 0.1065 | 0.046 | success, kept to the end 92; success, undone by the end 121; bowl-thrown 286; object-thrown 58; left-slowly 1; no-grasp 82; bad-grasp 78; not-delivered 122; dropped 79; not-released 146; not-resting 51; not-cleared 698; not-finished 57; not-held 129 |
| Diffusion Policy, state input, close drawer, training seed 1 | 200 | 1.000 | 0.990 | success, kept to the end 198; success, undone by the end 2 |
| Diffusion Policy, state input, close drawer, training seed 2 | 200 | 1.000 | 0.990 | success, kept to the end 198; success, undone by the end 2 |
| Diffusion Policy, state input, put in bowl (cube), training seed 1 | 200 | 0.855 | 0.065 | success, kept to the end 13; success, undone by the end 158; no-grasp 2; not-delivered 12; not-released 14; not-held 1 |
| Diffusion Policy, state input, put in bowl (cube), training seed 2 | 200 | 0.565 | 0.025 | success, kept to the end 5; success, undone by the end 108; no-grasp 1; bad-grasp 2; not-delivered 65; dropped 1; not-released 16; not-held 2 |
| Diffusion Policy, image input, close drawer | 200 | 0.805 | 0.780 | success, kept to the end 156; success, undone by the end 5; not-closed 39 |
| Diffusion Policy, image input, put in bowl (cube) | 200 | 0.030 | 0.030 | success, kept to the end 6; no-grasp 192; bad-grasp 1; not-delivered 1 |

The classes are computed from the logged flags; they do not correspond one to one to the generator's failure classes
of section 6. For the analytical runs, success at the end equals the kept fraction: 495, 490 and 496 of 500 episodes.
In "PPO, put in bowl (cube)", the object or the bowl left the work area in 346 episodes (section 8); one of them
succeeded at some step, and the other 345 are the classes bowl-thrown, object-thrown and left-slowly.

**PPO roll-outs and smoothness filter, close drawer**: six of the 26,000 roll-outs of section 8 (25,827 succeeded;
1,063 kept at the bound 6.348 mm/step²) were run again with the step logger: the three kept episodes and the three
successful episodes rejected only by the smoothness filter with the lowest seeds. Classes: kept by every filter 3,
rejected by the smoothness filter 3.

Selection: for every run and every class with at least one episode, the three episodes with the lowest seeds, plus
the first four episodes of every run in seed order.

**How to run.** The scripts name the runs by the short ids of `datagen/gallery/runs.py`: M1, M2 and M3 are the
analytical runs, P1 and P2 the PPO runs, X1 the PPO roll-outs and smoothness filter, S1 to S4 the state-input
Diffusion Policy runs and I1 and I2 the image-input runs, each in the order of the table above.
```bash
taskset -c $DATAGEN_CPUS $DG_PY datagen/gallery/collect_analytical.py --run M1
$DG_PY datagen/gallery/summary.py          # classes, and the comparison with the evaluation each run repeats
$DG_PY datagen/gallery/observations.py
$DG_PY datagen/gallery/select.py --out $DG/gallery/gallery_index.json
taskset -c $DATAGEN_CPUS $DG_PY datagen/gallery/render.py --index $DG/gallery/gallery_index.json --workers 3
$DG_PY datagen/gallery/page.py             # $DG/gallery/case_page/index.html and gallery_lite.html
$DG_PY datagen/gallery/checks.py           # $DG/gallery/case_page/checks.json
$DG_PY datagen/gallery/restore_render_check.py --run I1 --seed 20000000 --steps 40
```
`collect_analytical.py` reads the generator's summary of the run it repeats (section 6). The other tools work on the
runs that have been collected and list the others as missing.

**How it was checked.** `summary.py` compares every repeated run with the evaluation it repeats, episode by episode.
The outcome is the same in every episode of the PPO runs (2,000 of 2,000 each), of the two put-in-bowl analytical runs
(500 of 500 each), of the Diffusion Policy runs (200 of 200 each) and of the roll-outs (6 of 6). In the close-drawer
analytical run 498 of 500 agree: the episodes with seeds 335 and 461 swapped outcomes (one kept in the evaluation and
timed out when repeated, the other the reverse). Both used the generator's fallback planner, mplib's RRTConnect, whose
random sampling mplib 0.1.1 does not seed; the kept count is 495 in both.

While a clip is rendered, the task's own success test runs on every restored state; its
flags are compared with the logged ones, and success is recomputed as 5 consecutive steps of the recomputed flags:

| run | episodes | flag values compared | values that differ | largest pad-gap difference | largest tool-position difference |
|---|---|---|---|---|---|
| Analytical generator, close drawer | 8 | 3,620 | 0 | 0.026 µm | 0.12 µm |
| Analytical generator, put in bowl (ten YCB objects) | 13 | 23,480 | 0 | 0.037 µm | 0.12 µm |
| Analytical generator, put in bowl (cube) | 7 | 11,000 | 0 | 0.037 µm | 0.12 µm |
| PPO, close drawer | 13 | 7,800 | 0 | 15.9 µm | 22.1 µm |
| PPO, put in bowl (cube) | 40 | 80,000 | 1 | 18.0 µm | 29.3 µm |
| PPO roll-outs and smoothness filter, close drawer | 6 | 1,170 | 0 | 0.007 µm | 0.12 µm |
| Diffusion Policy, state input, close drawer, training seed 1 | 6 | 3,600 | 0 | 0.015 µm | 0.12 µm |
| Diffusion Policy, state input, close drawer, training seed 2 | 6 | 3,600 | 0 | 0.015 µm | 0.12 µm |
| Diffusion Policy, state input, put in bowl (cube), training seed 1 | 15 | 30,000 | 0 | 0.015 µm | 0.12 µm |
| Diffusion Policy, state input, put in bowl (cube), training seed 2 | 18 | 36,000 | 0 | 0.015 µm | 0.060 µm |
| Diffusion Policy, image input, close drawer | 10 | 6,000 | 0 | 0.015 µm | 0.12 µm |
| Diffusion Policy, image input, put in bowl (cube) | 9 | 18,000 | 0 | 0.015 µm | 0.12 µm |

One value differed: in the episode with seed 10000005 of "PPO, put in bowl (cube)", at step 21, the flag "gripper open" was logged true and recomputed false. The logged pad gap is 50.0085 mm, the recomputed one 49.9959 mm, and the threshold is the cube's 40 mm + 10 mm. No episode's class changes when it is computed from the recomputed flags (`datagen/gallery/render.py`).

**Limitations.**
- The PPO runs ran on the GPU backend; their states are restored on the CPU backend for the clips. Joint positions
  are restored exactly, but the link poses computed from them differ from the GPU's by micrometres (see the table
  above), and a flag that compares such a distance with a threshold can differ from the log.
- For the image-input runs, the policy images in the clips are rendered again from the restored states. Compared
  with the images the policy received (`collect_dp.py --dump-rgb-seeds` repeats the evaluation and saves them;
  `datagen/gallery/received_vs_rerendered.py` compares): close drawer 605 of 1,210
  frames identical, put in bowl 796 of 1,809; 99.85% and 99.73% of the differing pixels differ by 1 of 255 levels,
  and at most 5 and 2 pixels of a frame differ by more than 1 level.

## 11. The bridge

**What it is.** `bridge/` connects policies of other robots to the Enlight L + Grav. **DROID** is a large data set of
teleoperated demonstrations of a Franka Panda arm with a Robotiq 2F-85 gripper; **droid_100** is its public sample of
100 episodes. **BridgeData V2** is a data set of a WidowX 250 arm, the training domain of OpenVLA.
- `bridge/core/`: the canonical command (one target tool pose `[x, y, z, qw, qx, qy, qz]` in the arm's base frame plus
  a gripper width in metres), transforms, serial-chain kinematics (forward kinematics, Jacobian, damped
  least-squares inverse kinematics within joint limits), the safety envelope, and a kinematic model of the Enlight
  (kinematics only, with an optional first-order lag).
- `bridge/adapters/`: the **virtual Franka** (`virtual_franka.py`) is a Franka joint state q_v that stands in for the
  DROID robot. The policy receives q_v as its joint input; each action moves q_v by DROID's control law; the
  forward kinematics of q_v give a Franka grasp-centre pose, which the alignment (`alignment.py`,
  `bridge/configs/alignment.yaml`) turns into the Enlight's tool target. The grasp centres are aligned, not the
  flanges. `franka.py` holds the Franka kinematics with DROID's conventions. `delta_eef.py` is the adapter of LAP-3B:
  it turns the first 8 of LAP-3B's 16 relative end-effector steps into absolute targets, as LAP's DROID client does,
  and aligns them the same way. `replay.py` replays recorded DROID episodes through the adapters (section 14).
- State update of the virtual Franka:
  - joint-velocity actions v, `franka_response` form (the default): q_v ← q_v + gain ⊙ delta(v), where delta(v) is
    DROID's `joint_velocity_to_delta` (0.2 · v rad per step, scaled down when max|v| > 1) and gain (0.22–0.30 per
    joint) is the fraction of the commanded delta that DROID's Franka covered per step on droid_100;
  - joint-velocity actions, `franka_response_bias` form: per joint, a dead band and a constant offset added to the
    `franka_response` form, fitted on droid_100 (`bridge/configs/virtual_franka_bias.json`, section 14);
  - joint-velocity actions, `target` form: q_v ← q_v + delta(v);
  - joint-position actions, absolute-target form: q_v ← q_v + gain ⊙ (q_target − q_v).
  When the forward kinematics of q_v and the measured tool differ by more than 3 cm or 0.2 rad, q_v is reset to the
  Franka inverse kinematics of the measured tool pose.
- `bridge/policies/`: wrappers of four models. Two openpi models trained on DROID: `pi05_droid` (joint-velocity
  actions) and `pi05_droid_jointpos_polaris` (absolute joint-position actions). `lap_3b`, the LAP-3B checkpoint of
  LAP: a chunk of 16 end-effector steps of DROID's Franka relative to its current pose. `openvla_7b`, the openvla-7b
  checkpoint of OpenVLA: one end-effector step of the WidowX per request (5 Hz), with the normalisation statistics
  `bridge_orig`; `bridge/configs/openvla_bridge.yaml` maps the WidowX's frames to the Enlight's tool. Also the DROID
  observation and websocket client (`common.py`), access to the converted droid_100 sample (`droid_data.py`), each
  model's training-label definition (`labels.py`), and the open-loop evaluation (`openloop_eval.py`, `metrics.py`,
  section 13). `docs/LABELS.md` holds a label card for each model: which recorded signal its action labels are built
  from, chunk length, control rate, frames, gripper convention, normalisation and inputs.
- `bridge/policies/servers/`: launchers of the policy servers: openpi's server for the two openpi checkpoints and LAP's
  server for LAP-3B, both through `loopback_serve.py`, and OpenVLA's REST server (`vla-scripts/deploy.py`, loaded
  unmodified and subclassed in `loopback_openvla.py` to use PyTorch's SDPA attention). They bind the loopback address
  127.0.0.1 only; `bridge/tests/test_server_bind.py` checks it.
- Alignment profiles: `pedestal` (the Enlight's base at (0.15, 0, 0.15) m from the Franka's base; the Franka's grasp
  centre 0.1558 m from its flange, from mujoco_menagerie's Robotiq 2F-85) and `table_pad` ((0.175, 0, 0.015) m;
  0.1564 m, measured on ManiSkill's Robotiq 2F-85, section 12). Section 14 gives the measurements behind both.

**How to run.**
```bash
$DATA_ROOT/envs/bridge/bin/python -m pytest bridge/tests
$DATA_ROOT/envs/openvla/bin/python -m pytest bridge/tests/test_openvla_wrapper.py    # the tests that need TensorFlow
bash bridge/policies/servers/serve_pi05_droid.sh 8001                   # openpi environment, checkpoint from setup/fetch_models_and_data.sh
bash bridge/policies/servers/serve_lap.sh 8002                          # lap environment
bash bridge/policies/servers/serve_openvla_7b.sh 8003                   # openvla environment
bash bridge/policies/servers/serve_pi05_droid_jointpos_polaris.sh 8004  # openpi environment
```

**How it was checked.**
- Client parity: each wrapper builds the request exactly as the model's reference client builds it: openpi's DROID
  example client (`examples/droid/main.py`) for the two openpi models (`bridge/tests/test_policies.py`,
  `test_polaris.py`); LAP's DROID client (`scripts/real_robot/`) for LAP-3B, including the conversion of its response
  (`test_policies.py`); OpenVLA's BridgeData V2 client (`experiments/robot/bridge/`) for openvla-7b, including the
  image resize and the WidowX frame conventions of bridge_data_robot (`bridge/tests/test_openvla_wrapper.py`, 11
  tests).
- Round trips without a model: the training labels of each model, rebuilt from recorded data with the model's own
  label definition (`bridge/policies/labels.py`, `docs/LABELS.md`) and passed through the wrapper and the adapter,
  reproduce the recorded signal:
  - pi05_droid_jointpos_polaris: labels built from droid_100's recorded joint-position commands, passed through the
    server's output transforms and the wrapper, reproduce the recorded commands within 1.32e-7 rad (31,512 windows of
    100 episodes; tolerance 1e-4 rad);
  - pi05_droid, whose action is the joint-velocity command itself: the round trip is the identity, apart from the
    gripper (binarised at 0.5) and the clip of the velocities to [−1, 1];
  - LAP-3B: through `delta_eef`, the recorded grasp-centre path, with errors that round to 0.0 mm and 0.00° at every
    k = 1 … 8 (tip-space row of section 13);
  - openvla-7b: on all 5,537 labelled steps of the BridgeData V2 sample, the recorded state of the WidowX at the
    following step, within 1.9e-9 m and 3.0e-8 rad (tolerance 1e-4 m and 1e-3 rad).
- Fidelity of the virtual Franka on droid_100, without the Enlight: q_v starts at the recorded joints, the following
  h recorded actions are applied, and the grasp-centre position (`pedestal` profile) is compared with the recording;
  one window starts at every step of the 100 episodes (median / 90th percentile, mm):

  | horizon (steps) | `franka_response` | `target` | zero motion |
  |---|---|---|---|
  | 1 | 2.5 / 6.3 | 12.8 / 29.2 | 4.7 / 14.0 |
  | 8 | 18.4 / 45.5 | 97.6 / 213.7 | 36.2 / 104.6 |
  | 16 | 34.3 / 78.8 | 185.0 / 376.1 | 69.3 / 183.3 |
  | 45 | 82.8 / 158.7 | 386.7 / 672.4 | 151.9 / 335.0 |
  | whole episode | 281.2 / 579.3 | 567.2 / 1018.8 | 289.9 / 479.9 |

- Section 13 compares the four models with the recorded actions through these adapters; section 14 replays the
  recorded episodes through them into the kinematic model of the Enlight.

**Limitations.**
- The `franka_response` update leaves a systematic per-step residual on droid_100 (largest on J2, 1.62 mrad per
  step, and J6, 1.04 mrad per step). Integrating whole episodes open loop ends the grasp centre a median 166 mm above
  the recording (upward in 83% of the episodes; median rate 652 mm per minute). Section 14 gives the
  `franka_response_bias` form's numbers.
- The servers need the model environments and a GPU; openvla-7b's weights take 15.1 GB in bf16.

## 12. The simulated DROID robot and the arm swap

**What it is.** An experiment, all in the `table_pad` cell with the contact-force limit on, that drives the Enlight with
the two DROID models through the bridge and compares it with a simulated DROID robot.

- **The DROID robot** `panda_robotiq_droid` (`datagen/armswap/franka_robotiq.py`, generated by
  `make_franka_robotiq.py`): ManiSkill's Panda with ManiSkill's Robotiq 2F-85 on ManiSkill's coupling, mounted at 0°.
  Each four-bar loop of the gripper linkage is closed by a joint drive with locked translations; the two fingers
  share one target.
  - Grasp centre: 0.1564 m from the flange, measured as the pad centre at a 40 mm pad gap (`robotiq.py`); it moves
    from 144.2 mm (open) to 158.1 mm (closed).
  - Control as on DROID at 15 Hz: joint-velocity actions give the target measured joints + DROID's
    `joint_velocity_to_delta`; joint-position actions are absolute targets; the gripper position is binarised at
    0.5. The arm responds with a model of DROID's Franka plus a dead band and an offset
    (`datagen/configs/armswap_droid_response.yaml`, fitted on droid_100 by `fit_droid_response.py`). This model drives
    only the DROID robot; it is fitted separately from the `franka_response` gains of the bridge (section 11).
  - The gripper closes at most 0.088 of its stroke per step, the median of the largest per-step change over 186
    closings and 154 openings on droid_100: the full stroke takes 11.4 steps.
- **Tasks** `ArmSwapPutInBowl-v1` and `ArmSwapCloseDrawer-v1` (`datagen/armswap/tasks.py`), 450 steps (30 s). One seed
  gives the same scene for both robots. Bowl objects: the 4 cm red cube, the foam brick, the tomato soup can and the
  Rubik's cube (the L0 and L1 objects of section 5). Instructions: "close the drawer", and "put the <object> in the
  bowl" with the object's name as the instruction writes it: "put the red cube in the bowl", "put the foam brick in the
  bowl", "put the tomato soup can in the bowl" and "put the rubik's cube in the bowl". Work area: the object in x
  0.48–0.62 m and the bowl in x 0.43–0.58 m from the Franka's base, both in y −0.16 to 0.16 m; the drawer's push stroke
  0.29–0.535 m from the Enlight's base axis.
- **Cameras.** Exterior: the pose of exterior camera 1 of droid_100 episode 58, fixed in the Franka's base frame.
  Wrist: DROID's wrist-camera geometry relative to the Franka flange (`panda_link8`). On the Enlight the wrist camera
  is fixed to the Grav at the same camera-to-grasp-centre geometry, (−76.7, 33.3, −137.1) mm in the grasp-centre
  frame. Both cameras 320 × 180, fx = fy = 129.565, cx = 160, cy = 90; the model input is resized with padding to
  224 × 224 by openpi's `image_tools.resize_with_pad`.
- **The swap** (`datagen/armswap/ghost.py`, `shadows.py`): the Enlight, the Grav and the pad are not rendered (which
  also removes their shadows), and a Franka with a Robotiq is drawn instead, with no collision and no dynamics. Its
  pad centre is at the Grav's grasp centre, its opening equals the Grav's pad gap, its base stands at the virtual
  Franka's base, and its arm is the Franka inverse-kinematics solution seeded with the virtual Franka's state. It
  casts shadows like any body.
- **The oracle** (`datagen/armswap/oracle.py`): a scripted policy that uses the true scene and no images. Way-points of
  the grasp centre (bowl: above the object, down, close, lift, above the bowl, open, up; drawer: close the fingers,
  the drawer front, push), Franka inverse kinematics, and DROID actions in closed loop from the joint angles it
  receives, in both action forms. Each command inverts the response model of the DROID robot.
- **The runner** (`datagen/armswap/runner.py`, `batch.py`): every 8 steps it builds the request with the model's own
  wrapper (two 224 × 224 images, the 7 Franka joint angles, the gripper position and the instruction), queries the
  server on 127.0.0.1, and executes the first 8 actions of the returned chunk. Three conditions:
  - **A**: the actions go to the DROID robot, and the model sees it;
  - **B**: the actions go through the bridge to the Enlight, and the model sees the swapped images (a drawn Franka);
  - **C**: the actions go through the bridge to the Enlight, and the model sees the Enlight.

  The bridge path in B and C: the virtual Franka (`franka_response` for joint velocities, the absolute-target form
  for joint positions), the grasp-centre target, the safety envelope, the Enlight inverse kinematics (damped least
  squares, seeded with the last command, J3 held), and a joint-rate limit (each joint target moves at most its URDF
  velocity limit per step: 2.4958 rad/s for J1–J4, 5.8119 rad/s for J5–J7). The virtual Franka is reset to the
  Franka inverse kinematics of the measured tool pose at every request (sync `replan`, used for every result
  below); with sync `threshold` it is reset only when the two differ by more than 3 cm or 0.2 rad, as in section 11.
  `--conds` names B and C with their sync (`B_replan`, `C_threshold`, ...). With the oracle (50 episodes per task and
  action form), B succeeded in 199 of 200 episodes with sync `replan` and in 197 of 200 with sync `threshold`.
- **Logs.** The runner logs every step (the simulator state, the action, the states of both robots and of the
  virtual Franka, contact forces and the task's flags) and every request (the images and values sent, the
  response).
- **Measures** (`datagen/armswap/analyze.py`): success (the task's test held for 5 steps, at any step); the closest
  tool-to-target distance (the target is the object's centre, or the drawer's push point); the **grasp miss** (the
  grasp-centre to object-centre distance at the first step at which the gripper command turns to closed within 10 cm of
  the object); the **placement error** (the object's horizontal distance from the bowl's centre when it is first let go,
  and when it is last let go); the **virtual–actual offset** (the distance and the angle between the virtual Franka's
  grasp centre and the Enlight's, at the steps within 10 cm of the target; the table gives the distance); the
  **stages**, each marked at the first step at which it holds. Put in bowl: reached (the tool within 3 cm of the
  object's centre), grasped (the task's grasp test, `grasp_valid`), lifted (ManiSkill's grasp test, `is_grasped`, and
  the object at least 3 cm above its resting height), in bowl, "released, at rest" (one stage: the object at rest in the
  bowl, the gripper open, ManiSkill's grasp test false), success. Close drawer: touched (a robot link touches the
  drawer), moved (closed by 2 cm), closed (within 1 cm of closed), success.
- **Clips** (`datagen/armswap/clips.py`): per policy, task and seed, one clip with the conditions side by side and
  aligned in time, one episode of 450 steps per condition. Each column shows the two images the model received (for the
  oracle, the images built for a model, which the oracle does not use), a third-person view rendered from the logged
  simulator states, the stages and the gripper command as timelines (a stage's row is filled at the steps at which it
  holds), and live values (among them the virtual–actual offset, distance and angle). Clips were made for the first ten
  seeds of each task (30,000,000–30,000,009) and every policy. Per task, one open-loop clip of the first expert episode
  (the images as rendered and swapped, with the expert's and each model's predicted tool paths); and still sheets.

![A frame of an arm-swap clip: pi05_droid, close drawer, seed 30000000, step 180, conditions A, B and C](media/arm-swap-pi05-droid-close-drawer-step-180.png)

A frame of a clip: pi05_droid, close drawer, seed 30000000, step 180 of 450. Clips (MP4, 15 frames per second, in
`docs/media/`): [pi05_droid, close drawer, seed 30000000](media/arm-swap-pi05-droid-close-drawer-seed-30000000.mp4)
(success in A, B and C);
[pi05_droid_jointpos_polaris, put in bowl, seed 30000009](media/arm-swap-pi05-droid-jointpos-polaris-put-in-bowl-seed-30000009.mp4)
(success in A, B and C);
[scripted oracle, joint-position commands, put in bowl, seed 30000000](media/arm-swap-scripted-oracle-joint-position-put-in-bowl-seed-30000000.mp4)
(success in A and B).

**How to run.** The expert episodes are recorded first (`expert.py`, the analytical generator on the Enlight in this
cell, seeds 40,000,000–40,000,099, the first 20 recorded); `swap_views.py` and `open_loop.py` read them. A command with
a model needs that model's server (section 11) on the port given.
```bash
$DG_PY -m datagen.armswap.check_droid_robot                 # --part a|b|gripper: one part
$DG_PY -m datagen.armswap.check_grasp_hold --form velocity --trials 20
$DG_PY -m datagen.armswap.expert --task bowl --seeds 40000000:40000100 --num-procs 4 --name expert_bowl --save-first 20
$DG_PY -m datagen.armswap.expert --task drawer --seeds 40000000:40000100 --num-procs 4 --name expert_drawer --save-first 20
$DG_PY -m datagen.armswap.swap_views --task bowl --max_episodes 2
$DG_PY -m datagen.armswap.check_runner
$DG_PY -m datagen.armswap.batch --model oracle_velocity --tasks drawer --conds A,B_replan --seeds 30000000:30000003   # no server
$DG_PY -m datagen.armswap.batch --model pi05_droid --tasks bowl,drawer --conds A,B_replan,C_replan --seeds 30000000:30000050 --port 8001
$DG_PY -m datagen.armswap.analyze
$DG_PY -m datagen.armswap.summary                            # the tables of this section, from the result files
$DG_PY -m datagen.armswap.open_loop prepare                  # open loop on the expert episodes (below)
$DG_PY -m datagen.armswap.open_loop query --model pi05_droid --port 8001
$DG_PY -m datagen.armswap.open_loop query --model pi05_droid_jointpos_polaris --port 8004
$DG_PY -m datagen.armswap.open_loop evaluate                 # $DATA_ROOT/eval/armswap/open_loop.json
$DG_PY -m datagen.armswap.clips episodes --models pi05_droid --tasks drawer --seeds 30000000:30000010
$DG_PY -m datagen.armswap.clips open_loop
$DG_PY -m datagen.armswap.clips sheets --sheet-dir $DG/gallery/armswap_page/sheets
$DG_PY -m datagen.armswap.page                               # $DG/gallery/armswap_page/: index.html, gallery_lite.html
```

**How it was checked.**
- DROID robot (`check_droid_robot.py`): forward kinematics equal the bridge's Franka kinematics within 0.0009 mm and
  0.044° on 1000 random joint vectors. Replaying droid_100's recorded commands in free space, median grasp-centre
  error at 1, 8, 16 and 45 steps and over the whole episode, with one window starting at every 15th step (2,180
  windows at 1 step) and the `table_pad` grasp centre: this robot 1.0, 15.6, 33.2, 76.0 and 194.0 mm;
  `franka_response` 2.4, 18.1, 33.8, 83.0 and 281.5 mm; zero motion 4.6, 35.0, 68.9, 154.7 and 289.9 mm. With a
  window at every step, `franka_response` gives 2.5, 18.4, 34.3 and 82.8 mm, as in section 11.
- Grasp and hold (`check_grasp_hold.py`): the cube and the three L1 objects, 20 of 20 each, in both action forms.
- Swap (`swap_views.py`, 20 expert episodes per task from the analytical generator on the Enlight in this cell, the
  first 20 of the 100 seeds of section 4, 40,000,000–40,000,019): the drawn Franka's pad centre is within 0.0133 mm and 0.081° (bowl) and 0.0128 mm and 0.076° (drawer) of the Grav's grasp
  centre; its inverse kinematics failed in 0 of 2,720 and 0 of 1,266 frames; no swapped frame contains an Enlight,
  Grav or pad pixel (exterior and wrist, 3,986 frames); outside both robots and their geometric shadows, raw and
  swapped frames agree within 2 of 255 levels in every pixel (smallest fraction 1.0000).
- Runner (`check_runner.py`, with dummy servers that return zero motion or replay a scripted episode): 40 of 40 dry
  runs without error (2 dummy servers × 2 action forms × 5 conditions, A and B and C in both syncs, × 2 tasks); for every request the server's hash of
  the message equals the sender's (2,280 of 2,280); for the first request of an episode in A, B and C per task, the
  request bytes equal those of openpi's DROID client (6 of 6).
- Oracle in condition A: 50 of 50 per task and action form.

**What was measured.** 50 episodes per policy, task and condition (seeds 30,000,000–30,000,049). Distances are
medians in cm; for the virtual–actual offset the 90th percentile is in brackets. The oracle sees no images, so it has
no condition C. Intervals are bootstrap intervals over seeds (2,000 resamples).

| policy | task | success A / B / C | closest tool-to-target A / B / C | grasp miss, 3-D, A / B / C | placement error, first let-go, A / B / C | placement error, last let-go, A / B / C | virtual–actual offset B / C | success B − C | success A − B |
|---|---|---|---|---|---|---|---|---|---|
| scripted oracle, joint-velocity commands | put in bowl | 50/50 / 49/50 / – | 0.1 / 0.1 / – | 0.2 / 0.7 / – | 0.2 / 0.5 / – | 0.2 / 0.5 / – | 0.3 (0.8) / – | – | +0.02 [+0.00, +0.06] |
| scripted oracle, joint-velocity commands | close drawer | 50/50 / 50/50 / – | 0.4 / 0.1 / – | – | – | – | 0.2 (0.7) / – | – | +0.00 [+0.00, +0.00] |
| scripted oracle, joint-position commands | put in bowl | 50/50 / 50/50 / – | 0.1 / 0.2 / – | 0.2 / 0.8 / – | 0.2 / 0.4 / – | 0.2 / 0.4 / – | 0.2 (0.5) / – | – | +0.00 [+0.00, +0.00] |
| scripted oracle, joint-position commands | close drawer | 50/50 / 50/50 / – | 0.4 / 0.1 / – | – | – | – | 0.1 (0.5) / – | – | +0.00 [+0.00, +0.00] |
| pi05_droid | put in bowl | 10/50 / 0/50 / 1/50 | 2.8 / 5.8 / 4.0 | 3.9 / 6.6 / 5.2 | 8.8 / 8.2 / 18.8 | 8.8 / 8.2 / 18.8 | 0.1 (0.3) / 0.1 (0.4) | −0.02 [−0.06, +0.00] | +0.20 [+0.10, +0.32] |
| pi05_droid | close drawer | 49/50 / 47/50 / 47/50 | 3.8 / 5.2 / 3.9 | – | – | – | 0.3 (3.0) / 0.4 (3.4) | +0.00 [−0.10, +0.10] | +0.04 [−0.04, +0.12] |
| pi05_droid_jointpos_polaris | put in bowl | 41/50 / 21/50 / 26/50 | 1.7 / 2.3 / 0.7 | 4.0 / 5.7 / 3.2 | 8.9 / 3.0 / 3.7 | 3.8 / 2.7 / 3.0 | 0.2 (1.3) / 0.4 (2.5) | −0.10 [−0.30, +0.12] | +0.40 [+0.24, +0.56] |
| pi05_droid_jointpos_polaris | close drawer | 24/50 / 15/50 / 33/50 | 3.3 / 6.0 / 4.2 | – | – | – | 0.3 (1.4) / 0.4 (2.5) | −0.36 [−0.52, −0.20] | +0.18 [+0.00, +0.36] |

- Showing the models a drawn Franka (B) instead of the Enlight (C) did not raise their success in any of the four
  model/task pairs. For pi05_droid_jointpos_polaris in the close-drawer task it lowered it (15/50 against 33/50); in
  the other three pairs the difference is not distinguishable from 0.
- The swap increased the grasp miss: 6.6 cm against 5.2 cm (pi05_droid) and 5.7 cm against 3.2 cm
  (pi05_droid_jointpos_polaris).
- With the bridge alone (the oracle), the grasp miss grew from 0.2 cm on the Franka to 0.7–0.8 cm on the Enlight and
  the placement error from 0.2 cm to 0.4–0.5 cm.

**Open loop on expert episodes** (`$DG_PY -m datagen.armswap.open_loop prepare|query|evaluate`): at query points of
the 20 expert episodes per task (bowl: 329 query points, 301 with expert motion of at least 5 mm; drawer: 146, all
moving), each model receives the images as rendered ("raw", showing the Enlight), the swapped images, or uniform grey
images, with the instruction of the episode's object. Its predicted tool path over 8 steps is compared with the
expert's: the direction cosine (mean [bootstrap interval over the episodes]), the distance at step 8 (median and
90th percentile, mm), and the agreement of the gripper command with the expert's:

| task | source | cosine | step-8 distance, median | 90th percentile | gripper agreement |
|---|---|---|---|---|---|
| put in bowl | zero motion | – | 43.9 | 66.0 | 0.612 |
| put in bowl | constant velocity | 0.800 [0.762, 0.837] | 14.9 | 44.3 | – |
| put in bowl | pi05_droid, raw | 0.393 [0.319, 0.468] | 40.1 | 79.1 | 0.773 |
| put in bowl | pi05_droid, swapped | 0.472 [0.405, 0.540] | 39.4 | 76.8 | 0.771 |
| put in bowl | pi05_droid, grey | 0.147 [0.086, 0.214] | 58.9 | 112.9 | 0.613 |
| put in bowl | pi05_droid_jointpos_polaris, raw | 0.542 [0.492, 0.597] | 51.5 | 110.0 | 0.784 |
| put in bowl | pi05_droid_jointpos_polaris, swapped | 0.473 [0.429, 0.517] | 49.2 | 109.9 | 0.775 |
| put in bowl | pi05_droid_jointpos_polaris, grey | 0.184 [0.101, 0.259] | 62.3 | 143.1 | 0.666 |
| close drawer | zero motion | – | 53.9 | 71.0 | 0.726 |
| close drawer | constant velocity | 0.932 [0.914, 0.948] | 15.0 | 43.9 | – |
| close drawer | pi05_droid, raw | 0.566 [0.450, 0.656] | 37.5 | 89.9 | 0.808 |
| close drawer | pi05_droid, swapped | 0.430 [0.346, 0.507] | 47.2 | 105.4 | 0.820 |
| close drawer | pi05_droid, grey | −0.421 [−0.499, −0.344] | 109.1 | 147.8 | 0.681 |
| close drawer | pi05_droid_jointpos_polaris, raw | 0.485 [0.341, 0.610] | 42.9 | 104.0 | 0.701 |
| close drawer | pi05_droid_jointpos_polaris, swapped | 0.207 [0.086, 0.314] | 62.5 | 125.8 | 0.701 |
| close drawer | pi05_droid_jointpos_polaris, grey | −0.161 [−0.269, −0.049] | 71.5 | 149.6 | 0.611 |

Paired differences of the cosine (bootstrap over the 20 episodes): raw − swapped −0.080 [−0.168, +0.012] and
+0.069 [+0.009, +0.134] in the bowl task, +0.136 [+0.056, +0.213] and +0.278 [+0.130, +0.421] in the drawer task
(pi05_droid and pi05_droid_jointpos_polaris); swapped − grey +0.326 [+0.240, +0.416] and +0.290 [+0.191, +0.384]
(bowl), +0.851 [+0.761, +0.949] and +0.368 [+0.246, +0.487] (drawer). Both models use the images (swapped − grey is
above 0 in all four cases), and the swap did not raise the agreement with the Enlight's motion. The constant-velocity
reference knows the current motion, which the models do not.

![A frame of the open-loop clip: put in bowl, expert episode seed 40000000, query at step 56](media/arm-swap-open-loop-put-in-bowl-query-56.png)

A frame of the open-loop clip of the bowl task (expert episode seed 40000000, query at step 56): the images as rendered
(left) and swapped (right), with the expert's tool path over the following 8 steps (white) and the paths that
pi05_droid (orange) and pi05_droid_jointpos_polaris (blue) predicted from that image set. Clips (MP4):
[put in bowl](media/arm-swap-open-loop-put-in-bowl.mp4) (14 query points) and
[close drawer](media/arm-swap-open-loop-close-drawer.mp4) (6 query points).

**Limitations.**
- Condition A is the reference, not a success rate of 1: on the simulated DROID robot, pi05_droid succeeds in the
  bowl task in 10 of 50 episodes. The rendered scenes differ from DROID's camera recordings.
- The swapped wrist image differs from a Franka's at the same pose: because the Robotiq's pad centre moves along the
  flange axis with the opening, the Enlight's wrist camera sits −12.2 mm (open) to +1.7 mm (closed) along the tool
  axis from DROID's camera position at the same grasp centre. The swapped exterior image matches a Franka's in at
  least 99.99% of the pixels.
- The first-impact contact peaks reach 81.6–202.7 N before the limit acts.

## 13. Open-loop checks of the models on recorded episodes

**What it is.** Scripts that send observations of recorded episodes to the policy servers and compare the predicted
actions with the recorded ones. Nothing is executed and no simulator is involved.

- `bridge/policies/openloop_eval.py` evaluates pi05_droid and LAP-3B on droid_100; the windows, metrics and baselines
  are defined in `bridge/policies/metrics.py`. A window starts at every 15th step of the 46 episodes that have a
  language instruction, wherever 8 recorded steps follow (1,056 windows). pi05_droid is scored in its joint-velocity
  space (1 = 0.2 rad per step) on the 8 executed steps of its chunk: the cosine between the predicted and the recorded
  8 × 7 velocities, their mean absolute difference, and the gripper accuracy. LAP-3B is scored in DROID's Cartesian
  space: the position error of the predicted end-effector pose 8 steps ahead (endpoint error, mm), its rotation error
  (degrees) and, on the 864 windows that move at least 10 mm, the cosine between the predicted and the recorded
  displacement (direction cosine) and the ratio of their lengths. Two baselines use the same windows: zero motion,
  and repeat_last (the last recorded action, repeated). Intervals are 95% bootstrap intervals of the paired difference
  over episodes (10,000 resamples).
- Input variants each change one step of the input pipeline: `bgr` (colour channels reversed), `wrist_flip` (wrist
  image rotated by 180°), `swap_cams` (exterior and wrist images exchanged), `ext2` (exterior camera 2 instead of 1),
  `wrong_prompt` (the instruction of another episode), `state_units` (pi05_droid: joint positions in degrees; LAP-3B:
  positions in millimetres). `bridge/policies/lap_bgr_retest.py` repeats the `bgr` comparison of LAP-3B with three
  samples per window, because LAP-3B samples its chunk.
- `bridge/scripts/tip_space.py` compares the models and their adapters in one space: the position and rotation of the
  grasp centre in DROID's base frame k = 1 … 8 steps after the observation, after the model's adapter (section 11),
  against the recorded grasp-centre path. Its windows are the open-loop windows without t = 0 (1,010 windows of 46
  episodes). `bridge/scripts/polaris_checks.py` runs the checks of pi05_droid_jointpos_polaris (client parity, the
  round trip of section 11, its tip-space rows).
- openvla-7b on its own training domain: `bridge/scripts/openvla_bridge_infer.py` sends every labelled step of the 123
  episodes with an instruction of the BridgeData V2 sample to the server (4,079 windows); `openvla_bridge_eval.py`
  compares each response's position step with the recorded one, runs the round trips, and compares input variants
  with the unchanged input: `bgr`, `rot180` (image rotated by 180°), `wrong_prompt`, and `train_image`, the image
  exactly as OpenVLA's training pipeline produced it. `bridge/scripts/openvla_droid_infer.py` sends the tip-space
  windows of droid_100 to the same server.
- Labels: `bridge/policies/labels.py` rebuilds each model's training labels from recorded data with the model's own
  definition (`docs/LABELS.md`); `bridge/scripts/lap_label_parity.py` computes LAP-3B's label chunks with LAP's own
  code; `bridge/scripts/labels_citations.py --check` checks every file-and-line citation of `docs/LABELS.md` against
  the pinned checkouts.
- Inputs and viewers: `bridge/scripts/decode_eval_frames.py` decodes the droid_100 frames with TensorFlow, as both
  models' training pipelines do; `bridge/scripts/save_model_inputs.py` writes the exact images a wrapper sends as PNG
  files; `bridge/tools/path_viewer.py` draws one predicted chunk as a grasp-centre path in 3-D beside the recorded
  path. `bridge/scripts/run_openloop.sh` runs every variant of both models; `bridge/scripts/server_session.sh` starts
  one server, runs a list of client commands and stops the server it started.

**How to run.** With the servers of section 11 (pi05_droid on port 8001, LAP-3B on 8002, openvla-7b on 8003,
pi05_droid_jointpos_polaris on 8004):
```bash
B=$DATA_ROOT/envs/bridge/bin/python
$DATA_ROOT/envs/droid_data/bin/python bridge/scripts/decode_eval_frames.py --npz_dir $DATA_ROOT/datasets/droid_100_npz
$B -m bridge.policies.openloop_eval --model pi05_droid --port 8001
$B -m bridge.policies.openloop_eval --model lap_3b --port 8002 --variant bgr
$B -m bridge.policies.openloop_eval --model lap_3b --baselines_only      # no server: the two baselines only
for r in 1 2; do for v in none bgr; do                                    # two more samples for lap_bgr_retest
  $B -m bridge.policies.openloop_eval --model lap_3b --port 8002 --variant $v --out $DATA_ROOT/eval/openloop_rep/lap_3b/${v}_rep$r
done; done
$B -m bridge.policies.lap_bgr_retest
$DATA_ROOT/envs/lap/bin/python -m bridge.scripts.lap_label_parity
$B bridge/scripts/tip_space.py                                           # --model_free: the rows without a model
$B bridge/scripts/polaris_checks.py infer --port 8004
$B -m pytest bridge/tests/test_polaris.py > $DG_LOGS/pytest_polaris.log
$B bridge/scripts/polaris_checks.py evaluate --pytest-log $DG_LOGS/pytest_polaris.log
$B bridge/scripts/polaris_checks.py round_trip                           # no server
CUDA_VISIBLE_DEVICES= $DATA_ROOT/envs/openvla/bin/python -m bridge.scripts.openvla_bridge_infer --port 8003 \
  --episodes $DATA_ROOT/eval/openvla_bridge/episodes --out $DATA_ROOT/eval/openvla_bridge/responses
$DATA_ROOT/envs/openvla/bin/python -m pytest bridge/tests/test_openvla_wrapper.py \
  --junitxml $DATA_ROOT/eval/openvla_bridge/parity_junit.xml
$B -m bridge.scripts.openvla_bridge_eval
$B -m bridge.scripts.labels_citations --check                            # after setup/fetch_cited_sources.sh
```
Results go to `$DATA_ROOT/eval/openloop/`, `eval/tip_space/`, `eval/openvla_bridge/`, `eval/labels/` and
`eval/armswap/polaris_checks.json`.

**What was measured.** pi05_droid on droid_100 (46 episodes, 1,056 windows; episode means):

| metric | pi05_droid | zero motion | repeat_last | pi05_droid − zero motion | pi05_droid − repeat_last |
|---|---|---|---|---|---|
| cosine of the velocities | 0.7834 | 0 | 0.7422 | +0.7834 [0.7498, 0.8149] | +0.0412 [0.0166, 0.0655] |
| mean absolute difference | 0.0911 | 0.1587 | 0.0836 | −0.0676 [−0.0805, −0.0546] | +0.0075 [0.0002, 0.0150] |
| gripper accuracy | 0.9493 | 0.8925 | 0.9492 | +0.0568 [0.0259, 0.0934] | +0.0000 [−0.0149, 0.0151] |
| gripper accuracy where the gripper command changes (155 windows of 38 episodes) | 0.7952 | 0.3217 | 0.6314 | +0.4735 [0.3878, 0.5608] | +0.1638 [0.0943, 0.2332] |

LAP-3B on the same windows:

| metric | LAP-3B | zero motion | repeat_last | LAP-3B − zero motion | LAP-3B − repeat_last |
|---|---|---|---|---|---|
| endpoint error (mm) | 39.44 | 47.36 | 28.16 | −7.93 [−12.42, −3.38] | +11.28 [8.21, 14.50] |
| rotation error (°) | 6.341 | 6.181 | 4.408 | +0.161 [−0.393, 0.710] | +1.933 [1.505, 2.374] |
| direction cosine (864 windows) | 0.6994 | 0 | 0.7945 | +0.6994 [0.6329, 0.7590] | −0.0951 [−0.1635, −0.0298] |
| displacement ratio (864 windows) | 1.1637 | 0 | 1.1336 | +1.1637 [1.0643, 1.2767] | +0.0301 [−0.0782, 0.1519] |
| gripper accuracy | 0.9301 | 0.8925 | 0.9492 | +0.0376 [0.0048, 0.0769] | −0.0191 [−0.0340, −0.0044] |
| gripper accuracy where the gripper command changes | 0.7600 | 0.3217 | 0.6314 | +0.4383 [0.3332, 0.5418] | +0.1286 [0.0594, 0.2008] |

The median time per request was 0.074 s for pi05_droid and 0.073 s for LAP-3B. The input variants, 1,056 windows each
(episode means):

| variant | pi05_droid cosine | pi05_droid mean absolute difference | LAP-3B endpoint error (mm) | LAP-3B direction cosine | LAP-3B rotation error (°) |
|---|---|---|---|---|---|
| unchanged | 0.7834 | 0.0911 | 39.44 | 0.6994 | 6.34 |
| `bgr` | 0.6810 | 0.1170 | 40.82 | 0.6728 | 6.45 |
| `wrist_flip` | 0.6069 | 0.1290 | 44.63 | 0.5906 | 7.02 |
| `swap_cams` | 0.6529 | 0.1249 | 54.38 | 0.4101 | 7.97 |
| `ext2` | 0.7750 | 0.0912 | 38.37 | 0.7101 | 6.30 |
| `wrong_prompt` | 0.6103 | 0.1276 | 60.92 | 0.2811 | 8.25 |
| `state_units` | 0.0583 | 0.2359 | 48.04 | 0.3982 | 8.71 |

With three samples per window, `bgr` changes LAP-3B's endpoint error from 39.18 to 40.78 mm, +1.59 [−0.25, 3.53] mm;
the direction cosine by −0.015 [−0.036, 0.006] and the rotation error by +0.18 [−0.03, 0.40]°. Two samples of the
unchanged input differ by +0.04 [−2.08, 2.02] mm.

Tip space (1,010 windows of 46 episodes): the grasp-centre position k = 1 … 8 steps after the observation, against the
recorded path, in DROID's base frame (`pedestal` profile). Position error mean / median (mm); at k = 8 also the median
direction cosine (over the 871 windows that move at least 10 mm) and the rotation error (mean / median, degrees):

| row | k = 1 | k = 2 | k = 4 | k = 8 | direction cosine, k = 8 | rotation, k = 8 |
|---|---|---|---|---|---|---|
| zero motion | 6.8 / 5.3 | 13.6 / 10.5 | 26.7 / 20.7 | 50.8 / 38.7 | | 6.63 / 4.81 |
| persistence (repeats the recorded current velocity) | 1.3 / 0.9 | 3.6 / 2.6 | 10.9 / 8.5 | 33.3 / 26.3 | 0.925 | 4.75 / 3.65 |
| pi05_droid, `franka_response` | 4.0 / 2.8 | 8.3 / 6.3 | 17.2 / 13.9 | 32.6 / 27.5 | 0.895 | 4.83 / 3.93 |
| recorded joint velocities, `franka_response` | 4.0 / 2.8 | 7.2 / 5.4 | 13.4 / 10.5 | 24.8 / 19.9 | 0.942 | 3.38 / 2.94 |
| pi05_droid_jointpos_polaris, absolute-target form | 4.0 / 2.8 | 8.7 / 6.6 | 17.8 / 13.8 | 31.3 / 23.7 | 0.924 | 5.04 / 3.70 |
| recorded joint-position commands, absolute-target form | 4.0 / 2.8 | 6.5 / 4.8 | 9.5 / 7.2 | 11.7 / 9.0 | 0.990 | 1.51 / 1.23 |
| LAP-3B, `delta_eef` | 7.0 / 5.9 | 12.4 / 10.1 | 23.6 / 19.2 | 43.1 / 33.8 | 0.832 | 6.69 / 5.29 |
| LAP-3B's training labels, `delta_eef` | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 1.000 | 0.00 / 0.00 |

The rows of recorded actions and labels show the error that a policy predicting its labels exactly still has through
its adapter. Paired over episodes, LAP-3B − pi05_droid is +10.49 [6.29, 14.33] mm at k = 8, +6.90 [4.25, 9.25] mm
averaged over k = 1 … 8, and +1.86 [1.28, 2.39]° in rotation at k = 8. droid_100 is a subset of DROID, so these
episodes are probably part of the training data of the three models trained on DROID.

openvla-7b returns one step at 5 Hz, three steps of DROID's 15 Hz, so on droid_100 it is compared at k = 3 only, with
DROID's exterior camera 1 as its camera (657 windows move at least 10 mm by k = 3): position error mean / median 19.93
/ 15.93 mm (90th percentile 40.79 mm), direction cosine 0.649, rotation error 4.21 / 3.14°. At k = 3, zero motion gives
20.20 / 15.63 mm and 2.64 / 1.89°, pi05_droid 12.82 / 10.24 mm and LAP-3B 18.12 / 14.71 mm. Paired: openvla-7b − zero
motion −0.27 [−2.03, 1.40] mm and +1.57 [1.33, 1.82]°; openvla-7b − pi05_droid +7.10 [5.16, 9.00] mm and +2.32 [2.05,
2.62]°. The median time per request was 0.174 s.

openvla-7b on the BridgeData V2 sample (123 episodes with an instruction, 4,079 windows; episode means). Position
error of one step, |p[t] + a − p[t+1]|: 13.30 mm, against 16.99 mm for zero motion (−3.69 [−4.69, −2.68] mm) and 11.37 mm
for persistence (the last recorded step, repeated; +1.93 [1.05, 2.89] mm). Rotation error 3.15° (zero motion 2.94°,
persistence 2.42°); on the 3,519 windows whose recorded rotation is below 5° it is 2.64° against 2.09° for zero motion
(difference [0.42, 0.66]°), on the 560 others 6.29° against 7.91° ([−1.69, −0.95]°). Median direction cosine 0.853
over 3,358 moving windows (persistence 0.907). Gripper accuracy 0.918 (zero motion and persistence 1.000). Median time
per request 0.338 s. The input variants, on every third labelled step (1,402 windows; unchanged input 12.82 mm):

| variant | endpoint error change (mm) | rotation error change (°) | gripper accuracy change | responses identical to the unchanged input | gripper commands that flip |
|---|---|---|---|---|---|
| `bgr` | +0.11 [−0.42, 0.64] | +0.01 [−0.10, 0.12] | −0.006 [−0.019, 0.006] | 3.4% | 6.0% |
| `rot180` | +7.98 [6.83, 9.14] | +1.12 [0.92, 1.32] | −0.225 [−0.256, −0.195] | 0.1% | 29.6% |
| `wrong_prompt` | +7.46 [6.13, 8.85] | +0.90 [0.71, 1.09] | −0.083 [−0.106, −0.059] | 0.0% | 14.4% |
| `train_image` | −0.16 [−0.40, 0.07] | −0.02 [−0.07, 0.04] | +0.003 [−0.007, 0.012] | 41.5% | 2.8% |

`bgr` changes the input image by 22.8 grey levels on average (`rot180`: 66.7); the sample's mean colour saturation is
0.279, and 24.4% of its instructions name a colour. openvla-7b's checkpoint holds normalisation statistics for 25 data
sets, none of them DROID; in OpenVLA's code DROID is part of the first-stage training mixture only, with weight 0.06.
The exact labels, quantised to the 256 bins per dimension in which openvla-7b returns its actions, keep the position
within 1e-4 m on 40.0% of the steps and the rotation within 1e-3 rad on 94.2% (largest errors 26.1 mm and 0.224 rad);
10.4% of the labels lie outside the 1st–99th percentile range of the statistics in some dimension.

Labels: `labels.lap_label_chunks` (NumPy) and LAP's own TensorFlow code give the same label chunks on the 46 language
episodes (15,898 steps): largest difference 1.49e-8 m and 2.06e-7 rad, no gripper value different out of 254,368
(`bridge/tests/test_policies.py` compares them when `lap_label_parity.py` has run). `labels_citations.py --check`
finds all 158 citations of `docs/LABELS.md` (147 distinct) at their anchors in the pinned checkouts.

**Limitations.**
- Open-loop scores compare predictions with one recorded continuation; a prediction that differs from the recording
  is not necessarily a failure.
- The checks on droid_100 use 46 episodes; openvla-7b is compared on droid_100 at k = 3 only.

## 14. Replays of recorded episodes and geometry

**What it is.** Scripts that replay the 100 recorded droid_100 episodes without a model, through the bridge into the
kinematic model of the Enlight (section 11), and scripts that measure the geometry the alignment profiles and the
arm-swap cell use.

- `bridge/scripts/droid_replay.py`: (1) how DROID's actions map to joint motion; (2) the frame of DROID's recorded
  end-effector pose; (3) retargeting: the recorded grasp-centre paths through three paths into the kinematic model of
  the Enlight, without lag, over a grid of positions of the Enlight's base in the Franka's base frame. The paths are
  `absolute` (every recorded pose as a target), `delta_eef` (LAP-3B's training labels through its adapter) and the
  virtual Franka (the recorded joint velocities through its state update); (4) the fidelity of the virtual Franka
  (section 11).
- `bridge/scripts/closed_loop_replay.py`: the `delta_eef` and virtual-Franka paths in closed loop on the kinematic
  model, with a first-order joint-space tracking lag of 0, 50, 100 or 200 ms. The adapters read the model's measured
  tool pose; a new chunk starts every 8 steps. Without `--offset` it uses the best offset of `droid_replay.py`.
- `bridge/scripts/fit_response_bias.py`: five per-joint response models of the virtual Franka, fitted and evaluated on
  droid_100; it writes the parameters of the `franka_response_bias` update to `bridge/configs/virtual_franka_bias.json`.
- `bridge/scripts/table_pad_offset.py`: the forward offset of the Enlight's base in the `table_pad` profile, from the
  same reachability measure as the retargeting.
- `bridge/scripts/mount_sensitivity.py`: the retargeting numbers for other mounts of DROID's gripper on the flange.
- Cameras: `droid_raw_extrinsics.py` reads DROID's wrist-camera calibrations from the raw episodes in DROID's public
  bucket (the metadata and `trajectory.h5` of each episode only; network access); `droid_cameras.py` derives the
  exterior and wrist cameras of the arm-swap cell from DROID's calibrations; `wrist_flow.py` measures the direction
  of the gripper's closing axis from the optical flow of the wrist images; `wrist_orientation.py` finds the episodes
  whose wrist image is stored rotated by 180°; `wrist_contact_sheet.py` draws a sheet of wrist frames to check both by
  eye.

**How to run.**
```bash
B=$DATA_ROOT/envs/bridge/bin/python
$B -m bridge.scripts.droid_replay                        # --quick: 10 episodes and a coarse grid
$B -m bridge.scripts.closed_loop_replay --offset 0.15 0 0.15
$B -m bridge.scripts.closed_loop_replay --offset 0.15 0 0.15 --paths virtual_franka virtual_franka_bias \
  --out $DATA_ROOT/eval/response_bias/closed_loop_replay_bias.json --fig_dir $DATA_ROOT/eval/response_bias/figs
$B -m bridge.scripts.fit_response_bias                   # writes bridge/configs/virtual_franka_bias.json
$B -m bridge.scripts.table_pad_offset                    # --quick: 10 episodes, three offsets
$B -m bridge.scripts.mount_sensitivity                   # after droid_replay
$B -m bridge.scripts.wrist_flow && $B -m bridge.scripts.wrist_orientation && $B -m bridge.scripts.wrist_contact_sheet
$B -m bridge.scripts.droid_raw_extrinsics && $B -m bridge.scripts.droid_cameras    # network access
```
Results go to `$DATA_ROOT/eval/replay/`, `eval/response_bias/`, `eval/geometry/` and `eval/armswap/`.

**What was measured.**
- Actions and timing (32,012 transitions of 100 episodes). DROID stores each joint-position action as the joint
  position plus `joint_velocity_to_delta(v)`, 0.2 · v rad per step (fitted scale 0.1969–0.1976 rad per unit). The
  correlation between an action's delta and the recorded joint motion is 0.850–0.918 per joint when the action is
  applied to the step at which it is recorded, and 0.903–0.944 when it is applied to the following step, as DROID's
  collection loop does (observe, compute, sleep, step). Then the recorded motion covers 0.223–0.303 of the delta per
  step, the gains of the `franka_response` update.
- Frame: DROID's recorded end-effector pose is the forward kinematics of `panda_link8` in DROID's Franka model. On
  32,212 samples the best constant transform between the two is the identity (translation below 1e-10 m), and the
  residual is at most 4.3e-8 m and 1.3e-5°.
- Retargeting. A target is reachable when the Enlight's inverse kinematics within its soft joint limits ends within
  1 mm and 0.57°. Over the grid x = 0 … 0.45 m and z = −0.10 … 0.35 m (steps of 0.05 m, y = 0), the reachable fraction
  of the recorded grasp-centre targets ranges from 0.201 to 0.820. The highest is at (0.15, 0, 0.15) m, the `pedestal`
  profile's offset: 82.0% of the targets, 36 of the 100 episodes reachable throughout, IK residual mean 10.5 mm.
  Moving the base sideways by 0.05 to 0.15 m gives 75.6–81.3%. At this offset, without lag, the paths reach 93.5%
  (`delta_eef`; 37 episodes throughout), 78.8% (virtual Franka, `franka_response`; 23) and 52.1% (virtual Franka,
  `target`; 1). Of 400 sampled unreachable targets, inverse kinematics restarted from random joint configurations
  reaches 1.25%; the others keep a median residual of 32.8 mm and 6.0°.
- Closed-loop replay at (0.15, 0, 0.15) m, on the 36 episodes whose recorded path is reachable throughout. Each lag is
  compared with the run without lag: coverage, the median fraction of a chunk's commanded displacement covered when
  the following chunk starts; delay, the time shift that best aligns the two paths; settled error, the distance
  between the two end poses after a 1 s settle; and the episodes whose settled error exceeds 50 mm. Values for the
  lags 0 / 50 / 100 / 200 ms:

  | path | coverage | delay (ms) | settled error, median / 90th percentile (mm) | episodes over 50 mm | re-synchronisations per minute |
  |---|---|---|---|---|---|
  | `delta_eef` | 1.000 / 0.958 / 0.875 / 0.711 | 0 / 34 / 91 / 187 | 0 / 11.6 / 36.2 / 81.8; 0 / 20.1 / 56.4 / 121.7 | 0 / 0 / 7 / 29 | |
  | virtual Franka, `franka_response` | 1.000 / 0.958 / 0.884 / 0.759 | 0 / 18 / 68 / 160 | 0 / 0 / 0 / 3.9; 0 / 3.8 / 19.9 / 64.4 | 0 / 0 / 2 / 6 | 2.34 / 2.34 / 2.54 / 4.16 |
  | virtual Franka, `target` | 1.000 / 0.950 / 0.869 / 0.703 | 0 / 27 / 97 / 278 | 0 / 89.2 / 256.4 / 515.3; 0 / 585.0 / 1012.1 / 1048.4 | 0 / 22 / 31 / 35 | 37.17 / 38.19 / 54.44 / 79.73 |
  | virtual Franka, `franka_response_bias` | 1.000 / 0.958 / 0.884 / 0.759 | 0 / 18 / 68 / 160 | 0 / 0 / 0 / 0.2; 0 / 2.2 / 7.6 / 51.1 | 0 / 0 / 1 / 4 | 1.02 / 1.02 / 1.02 / 3.15 |

  The virtual Franka's path ends a median 262–284 mm from the recorded end pose with `franka_response` and 179–183 mm
  with `franka_response_bias`, at every lag (its open-loop drift, section 11). Over all 100 episodes, the settled error
  of `franka_response` is 0 / 1.0 / 3.1 / 40.0 mm (median), with 0 / 5 / 7 / 41 episodes over 50 mm.
- Response models (5-fold cross-validation by episode; held-out windows as in the fidelity table of section 11,
  median / 90th percentile of the grasp-centre error in mm; end of episode: median vertical offset, fraction of
  episodes that end above the recording, median drift rate):

  | model, per joint | parameters | 8 steps | 45 steps | whole episode | end of episode |
  |---|---|---|---|---|---|
  | `gain_only`: y = g·d | 7 | 18.4 / 45.7 | 82.8 / 158.9 | 281.9 / 579.2 | +165.4 mm, 0.83, 653 mm/min |
  | `gain_offset`: y = g·d + b | 14 | 17.2 / 44.8 | 74.7 / 151.4 | 208.1 / 524.9 | +32.9 mm, 0.56, 176 mm/min |
  | `gain_gravity_offset`: gravity-shaped terms of a payload at the flange | 36 | 17.3 / 44.8 | 74.1 / 150.5 | 210.0 / 499.5 | +26.7 mm, 0.57, 99 mm/min |
  | `gain_trig_offset`: ridge regression on sin q, cos q | 112 | 17.3 / 44.9 | 74.8 / 151.7 | 198.5 / 494.4 | +36.7 mm, 0.55, 169 mm/min |
  | `deadband_offset`: y = g·max(abs(d) − w, 0)·sign(d) + b | 21 | 18.0 / 46.7 | 74.7 / 154.0 | 175.3 / 535.2 | +9.1 mm, 0.53, 55 mm/min |
  | zero motion | 0 | 36.2 / 104.6 | 151.9 / 335.0 | 289.9 / 479.9 | +124.0 mm, 0.73, 377 mm/min |

  y is the joint motion of one step, d the commanded delta, q the joint position; `gain_only` refits g on each
  training fold, so its numbers differ slightly from the `franka_response` column of section 11. Among the models
  that reduce the held-out mean residual of J2 and J6 by at least 70% and keep the 8-step median within 1 mm of
  `gain_only`, the script selects the one with the smallest held-out vertical offset, `deadband_offset`. Its median
  absolute vertical offset (105.4 mm) is above half of `gain_only`'s (178.2 mm), the script's third criterion, so the
  file records `meets_all_criteria: false`. Leaving out one lab at a time (13 labs), the whole-episode error of
  `deadband_offset` is 194.4 / 561.9 mm with a vertical offset of +5.6 mm and 19 mm/min (`gain_only`: 281.6 / 580.6 mm,
  +171.0 mm, 656 mm/min). Fitted on all episodes, its held-out mean residual is 0.005 mrad per step on J2 (1.619
  with `gain_only`) and −0.009 on J6 (1.036). In the tip-space comparison of section 13, pi05_droid with
  `franka_response_bias` gives 32.2 / 25.9 mm at k = 8 (paired difference to `franka_response` −0.42 [−1.14, 0.34] mm;
  rotation −0.27 [−0.42, −0.13]°), and the recorded joint velocities 24.3 / 19.1 mm.
- `table_pad` offset. With the Enlight's base on the pad (z = 0.015 m) and the `table_pad` grasp centre (0.1564 m), the
  reachable fraction for x = 0, 0.025, … 0.45 m is 35.9, 43.8, 50.7, 57.0, 64.1, 69.3, 73.2, 74.6, 74.0, 72.3, 69.1,
  66.4, 62.8, 60.1, 57.2, 54.3, 51.6, 48.2 and 44.8%. The highest is at x = 0.175 m: 74.6%, 22 of 100 episodes
  reachable throughout, IK residual mean 22.3 mm (95th percentile 107.0 mm). The `pedestal` offset (0.15, 0, 0.15) m
  with the same grasp centre reaches 82.0% (35 episodes throughout).
- Mount of DROID's gripper. Reachable targets (%) / episodes reachable throughout (of 100) at (0.15, 0, 0.15) m, for
  rotations of the grasp-centre frame about the flange z axis and distances of the grasp centre from the flange:

  | rotation | grasp centre from the flange (m) | `absolute` | `delta_eef` | virtual Franka, `franka_response` |
  |---|---|---|---|---|
  | 0° (the `pedestal` profile) | 0.1558 | 81.98 / 36 | 93.53 / 37 | 78.79 / 23 |
  | 45° | 0.1558 | 81.95 / 36 | 93.49 / 37 | 79.29 / 23 |
  | 90° | 0.1558 | 81.98 / 36 | 93.53 / 37 | 78.63 / 23 |
  | 135° | 0.1558 | 81.82 / 36 | 93.45 / 37 | 79.00 / 23 |
  | 90° | 0.1408 | 81.54 / 33 | 93.26 / 35 | 79.22 / 22 |
  | 90° | 0.1708 | 82.17 / 33 | 93.77 / 35 | 81.02 / 26 |

  The row of the `pedestal` profile equals the numbers of `droid_replay.py` (checked to 1e-12).
- Closing axis from the wrist images (OpenCV Farneback optical flow on consecutive frames; a synthetic shift of a
  recorded frame is recovered within 0.03 px). The image x axis lies at psi = −92.24° [−98.03, −86.76] about the
  flange z axis (98 episodes); the closing axis lies at beta = −1.51° [−2.95, −0.16] in the image (74 episodes); so the
  closing axis lies at −89.80° [−95.88, −83.87] about the flange z axis, and the rotation of the grasp-centre frame is
  0.20° [−5.88, 6.13], consistent with the 0° of the `pedestal` profile. Per lab (labs with at least 3 episodes) the
  rotation lies between −7.3° and +14.5°, except one lab with 3 episodes (75.1° [19.7, 138.1]).
- Wrist-camera calibrations of 26 raw episodes from 11 labs (34 requested; 8 are not in the bucket): the camera-to-
  flange transform is constant within every episode; psi has a circular mean of −89.76° (range −91.50° to −86.10°); the
  camera's tilt from the flange z axis has a median of 19.2° (14.6–23.5°). The median camera position is (−76.7, 33.3,
  19.3) mm in `panda_link8`, its viewing direction (0.329, −0.008, 0.944).
- Exterior camera 1 is calibrated in the raw data of 80 of the 100 episodes (the others are not in the bucket). The
  median position is (0.193, 0.470, 0.415) m in the Franka's base frame; the median absolute deviations are 0.230 m and
  25.2°. Episode 58 is the episode closest to the median pose (0.129 m and 0.0° from it); the arm-swap cell uses its
  pose (section 12).
- Wrist image orientation: 91 episodes store the wrist image upright, 5 rotated by 180° (episodes 41, 49, 53, 63 and
  87), and 4 are unclear (46, 84, 95, 99). Of the 8 episodes that the flow flags as rotated, 3 are (41, 49, 87); 53
  and 63 are rotated without being flagged. The contact sheet has 31 tiles.

**Limitations.**
- The replays use the kinematic model of the Enlight with a first-order lag: no dynamics, contacts or images.
- The camera and mount measurements use the droid_100 episodes and the raw data of DROID's public bucket only.

## 15. Tests

Two suites, each in its own environment, and the tests of the openvla-7b wrapper in the openvla environment:

```bash
$DG_PY -m pytest datagen/tests                                # simulation environment
$DATA_ROOT/envs/bridge/bin/python -m pytest bridge/tests       # bridge environment
$DATA_ROOT/envs/openvla/bin/python -m pytest bridge/tests/test_openvla_wrapper.py
```

The bridge tests read the URDFs of the Enlight that `setup/fetch_and_generate.sh` generates in `bridge/assets/`.

| file | what it checks |
|---|---|
| `datagen/tests/test_grav.py` | the Grav model and its width controller; one partial-reset test on the GPU backend |
| `datagen/tests/test_controllers.py` | the batched forward kinematics and Jacobian of the arm's controllers against pytorch_kinematics and the simulated articulation |
| `datagen/tests/test_tasks.py` | the success tests of both tasks in success and near-miss states, including the 5-step hold; the drawer's work area; exact replay of a saved state |
| `datagen/tests/test_armswap.py` | the `table_pad` cell: the Robotiq's pad gap and pad centre, one scene for both robots, the work areas, the drawn Franka against the Franka articulation, the hidden Enlight and its shadows, the Robotiq's stroke speed, the joint-rate limit, a short run of the runner in each condition, the measures |
| `datagen/tests/test_demo_reset.py` | resets from demonstration states on the GPU backend |
| `datagen/tests/test_diag_work_area.py` | the work-area summary of PPO evaluation episodes |
| `datagen/tests/test_dp_rgbd.py` | the observation of the image-input Diffusion Policy in its training data and in the evaluation environment |
| `datagen/tests/test_gallery_classify.py` | the case-gallery classes on synthetic flag sequences: every episode gets exactly one class |
| `datagen/tests/test_select_ckpt.py` | the rule that picks a PPO checkpoint |
| `bridge/tests/test_core.py` | kinematics, the kinematic model of the Enlight and the safety envelope |
| `bridge/tests/test_adapters.py` | alignment round trips, the gripper mapping, the `delta_eef` path against LAP's conversion, the virtual Franka (DROID's control law, joint limits, resets), the batched kinematic model and the batched replays against the single-arm classes, the alignment profiles |
| `bridge/tests/test_virtual_franka_bias.py` | the `franka_response_bias` update against the fit script's models, its reduction to `franka_response` without offsets, its absolute-target form, the parameter file |
| `bridge/tests/test_policies.py` | the requests of pi05_droid and LAP-3B against their reference clients; LAP-3B's response conversion against LAP's helpers; the open-loop metrics and bootstrap; LAP-3B's label chunks against LAP's own code |
| `bridge/tests/test_polaris.py` | the request of pi05_droid_jointpos_polaris, the execution of absolute joint targets, the round trip of its labels through its server's transforms |
| `bridge/tests/test_openvla_wrapper.py` | the openvla-7b request and image resize against OpenVLA's BridgeData V2 client; the WidowX frames and Euler conventions against bridge_data_robot; the round trip of the labels on extracted BridgeData V2 episodes |
| `bridge/tests/test_labels_citations.py` | every citation of `docs/LABELS.md` at its anchor in the pinned checkouts |
| `bridge/tests/test_tools.py` | the path viewer's projection and adapter paths |
| `bridge/tests/test_server_bind.py` | every policy-server launcher refuses an address other than the loopback address; an end-to-end run listens on the loopback address only |

A test that needs something outside the repository is skipped when it is missing: a GPU (`test_grav.py`,
`test_demo_reset.py`, `test_dp_rgbd.py`), the analytical cube recording `bowl_L0` (`test_demo_reset.py`), the
render cache `analytical_drawer` (`test_dp_rgbd.py`), the pi05_droid_jointpos_polaris checkpoint (`test_polaris.py`),
the openpi environment (`test_server_bind.py`), the LAP checkout or LAP's label chunks (`test_policies.py`), the
checkouts of `setup/fetch_cited_sources.sh` (`test_labels_citations.py`, `test_openvla_wrapper.py`), TensorFlow, the
OpenVLA checkout or the extracted BridgeData V2 sample (`test_openvla_wrapper.py`).

## 16. Known limitations

- This repository contains simulation and checks on recorded data only.
- The robot model's limitations are listed in section 3.
- The recordings, the PPO and Diffusion Policy runs and the case gallery use the `pedestal` cell, with the
  contact-force limit off; only the arm-swap experiment uses the `table_pad` cell.
- PPO in the put-in-bowl task reached a success_once of 0.1065 at the cube level, and in 0.173 of its episodes the
  object or the bowl left the work area (section 8). No PPO policy exists for the levels L1 and L2.
- The rl_drawer episodes are the smoothest 4% of the close-drawer policy's successful roll-outs (median smoothness
  5.95 against 8.83 mm/step² for all successful roll-outs).
- The Diffusion Policy with image input reached 0.030 in the put-in-bowl task.
- The virtual Franka drifts upward over long horizons (sections 11 and 14).
- The replays of recorded episodes use the kinematic model of the Enlight, without dynamics or contacts (section 14).
- Datasets and checkpoints are not part of this repository, and of the galleries' clips it holds only the 10 in
  `docs/media/`; the setup scripts fetch the third-party code, models and data at pinned versions (THIRD_PARTY.md).
