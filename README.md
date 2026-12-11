# enlight-l-sim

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
