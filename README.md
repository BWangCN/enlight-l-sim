# enlight-l-sim

<p align="center"><img src="docs/media/preview-put-in-bowl.gif" width="512" alt="The simulated Enlight L arm with the Grav gripper picks up a YCB object and puts it in a bowl"></p>
<p align="center"><sub>The analytical generator puts one of ten YCB objects in the bowl (pedestal cell, seed 0), seen from a render-only camera.</sub></p>

A simulation of the Enlight L arm with the Grav gripper in ManiSkill 3. It contains:

- the robot model (a ManiSkill agent) and two cells, `pedestal` and `table_pad`;
- two table-top tasks, put-in-bowl and close-drawer, with two cameras, and ManiSkill's pick-cube task with this robot;
- an analytical data generator (motion planning on the simulator's true poses) and quality checks of its recordings;
- PPO and Diffusion Policy, trained in simulation, with their measured success rates;
- a case-gallery tool that classifies episodes, renders clips from saved simulator states and builds the pages;
- a bridge that drives the simulated Enlight with policies of other robots: wrappers and loopback-only servers of
  four models (pi05_droid, pi05_droid_jointpos_polaris and LAP-3B for DROID's Franka robot, openvla-7b for the WidowX
  arm of BridgeData V2), a simulated DROID robot, and an experiment that compares the two robots in simulation;
- open-loop checks of the four models on recorded DROID and BridgeData V2 episodes, replays of recorded DROID episodes
  through the bridge, a fitted bias correction of the bridge's virtual Franka, and measurements of DROID's camera and
  gripper geometry.

Everything in this repository runs in simulation or on recorded data.

- `docs/OVERVIEW.md`: every component, how to run it, how it was checked and what was measured.
- `docs/LABELS.md`: label cards of the four models that the bridge wraps.
- `THIRD_PARTY.md`: third-party code, models, assets and data, with sources, commits and licences. None of it is
  part of this repository; the setup scripts fetch it.
- `docs/media/`: images and clips of the simulation (below).

## Images and clips

The files in `docs/media/` are renders of this simulation from its case gallery and its arm-swap gallery
(`docs/OVERVIEW.md`, sections 10 and 12). The GIFs are shortened previews; the MP4 files are the full clips, at 15
frames per second (download them, or open them in a browser or a video player).

**Arm swap** (`table_pad` cell). pi05_droid closes the drawer; one seed in three conditions, side by side and aligned in
time. A: the simulated DROID robot (a Franka with a Robotiq 2F-85) executes the model's actions, and the model sees it.
B: the Enlight executes them through the bridge, and the model sees a Franka drawn in place of the Enlight. C: the
Enlight executes them, and the model sees the Enlight. In each column: the two 224 × 224 images of the model's last
query, a third-person view of what happened, live values and the stage timelines. The preview shows 12 s of the
30 s episode, from step 30, at 7.5 frames per second.

<img src="docs/media/preview-arm-swap-close-drawer.gif" width="960" alt="Conditions A, B and C of the arm swap side by side: pi05_droid closes the drawer with the simulated DROID robot and with the Enlight">

**Open loop on an expert episode.** An episode of the analytical generator on the Enlight in the `table_pad` cell,
shown to the two models without executing their actions. Left: the images as rendered (the Enlight); right: the
swapped images (a Franka drawn in). Drawn into the exterior images: the expert's tool path over the following 8 steps
(white) and each model's predicted path (orange: pi05_droid; blue: pi05_droid_jointpos_polaris).

<img src="docs/media/preview-open-loop-put-in-bowl.gif" width="904" alt="Open loop on an expert episode: the images as rendered and swapped, with the expert's and the two models' tool paths">

| clip (MP4) | episode |
|---|---|
| [Analytical generator, put in bowl (ten YCB objects)](docs/media/case-analytical-generator-put-in-bowl-ycb-seed-0.mp4) | `pedestal` cell, seed 0: success, kept to the end |
| [Analytical generator, close drawer](docs/media/case-analytical-generator-close-drawer-seed-0.mp4) | `pedestal` cell, seed 0: success, kept to the end |
| [PPO, put in bowl (cube)](docs/media/case-ppo-put-in-bowl-cube-seed-10000039.mp4) | `pedestal` cell, seed 10000039: success, kept to the end |
| [PPO, put in bowl (cube)](docs/media/case-ppo-put-in-bowl-cube-seed-10000000.mp4) | `pedestal` cell, seed 10000000: bowl-thrown (the bowl left the work area) |
| [Diffusion Policy, image input, put in bowl (cube)](docs/media/case-diffusion-policy-image-input-put-in-bowl-cube-seed-20000035.mp4) | `pedestal` cell, seed 20000035: success, kept to the end |
| [Arm swap: pi05_droid, close drawer](docs/media/arm-swap-pi05-droid-close-drawer-seed-30000000.mp4) | `table_pad` cell, seed 30000000: success in A, B and C |
| [Arm swap: pi05_droid_jointpos_polaris, put in bowl](docs/media/arm-swap-pi05-droid-jointpos-polaris-put-in-bowl-seed-30000009.mp4) | `table_pad` cell, seed 30000009: success in A, B and C |
| [Arm swap: scripted oracle, joint-position commands, put in bowl](docs/media/arm-swap-scripted-oracle-joint-position-put-in-bowl-seed-30000000.mp4) | `table_pad` cell, seed 30000000: success in A and B (the oracle sees no images, so it has no condition C) |
| [Open loop on an expert episode, put in bowl](docs/media/arm-swap-open-loop-put-in-bowl.mp4) | `table_pad` cell, expert episode seed 40000000, 14 query points |
| [Open loop on an expert episode, close drawer](docs/media/arm-swap-open-loop-close-drawer.mp4) | `table_pad` cell, expert episode seed 40000000, 6 query points |

## Quick start

Requirements: Linux, an NVIDIA GPU with a Vulkan driver (ManiSkill renders with Vulkan), `git`, and
[uv](https://docs.astral.sh/uv/) on the `PATH`.

```bash
source env.sh                        # DATA_ROOT defaults to ./data; set DATA_ROOT first to use another disk
bash setup/setup_sim_env.sh          # simulation environment: $DG/envs/ms3
bash setup/fetch_and_generate.sh     # flexiv_description, ManiSkill assets, generated robot assets
$DG_PY -m pytest datagen/tests       # simulation tests
```

A first run of the analytical generator (20 close-drawer episodes):

```bash
taskset -c $DATAGEN_CPUS $DG_PY datagen/scripts/gen_analytical.py --task drawer --seeds 0:20 --num-procs 4 --name drawer_test
```

The bridge, the policy servers, the checks on recorded episodes and the arm-swap experiment need five more
environments, four checkpoints (about 12.4 GB each for the two openpi checkpoints and LAP-3B, 15.1 GB for
openvla-7b), droid_100 (about 2.2 GB) and a sample of BridgeData V2 (376 MB):

```bash
bash setup/setup_model_envs.sh       # bridge, openpi, droid_data and lap environments
bash setup/setup_openvla_env.sh      # openvla environment
bash setup/fetch_models_and_data.sh  # checkpoints and data samples, converted for the bridge
bash setup/fetch_cited_sources.sh    # the repositories that docs/LABELS.md cites, for its citation check
$DATA_ROOT/envs/bridge/bin/python -m pytest bridge/tests
$DATA_ROOT/envs/openvla/bin/python -m pytest bridge/tests/test_openvla_wrapper.py
```

`source env.sh` again in every new shell.
