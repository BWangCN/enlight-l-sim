# Third-party code, models, assets and data

Nothing third-party is part of this repository. The setup scripts fetch each item below from its source at the
commit, revision or version given. The two openpi checkpoints carry no version; every file of them is checked against
the MD5 that the bucket lists (`bridge/scripts/fetch_gcs_public.py` writes a manifest of name, size and MD5). The two
Hugging Face checkpoints are fetched at a fixed revision: `bridge/scripts/fetch_openvla_7b.py` checks every file of
openvla-7b against the hub's own hashes, and `setup/fetch_models_and_data.sh` checks the SHA-256 of LAP-3B's
normalisation statistics. Licences are as stated in the fetched source or its model card; where the fetched source
states none, this file says so.

## Fetched by the setup scripts

| item | source | commit or version | licence | fetched by, used for |
|---|---|---|---|---|
| ManiSkill | https://github.com/haosulab/ManiSkill | 62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3 (3.0.1) | Apache License 2.0 | `setup/setup_sim_env.sh`; the simulator |
| ManiSkill YCB objects | ManiSkill's asset download `ycb` | as served to ManiSkill 3.0.1 | none stated in the downloaded asset | `setup/fetch_and_generate.sh`; the bowl and the objects of the put-in-bowl task |
| ManiSkill-Robotiq_2F (Robotiq 2F-85) | ManiSkill's asset download `robotiq_2f`, https://github.com/haosulab/ManiSkill-Robotiq_2F | v0.1.0 | none stated in the downloaded asset | `setup/fetch_and_generate.sh`; the gripper of the simulated DROID robot |
| flexiv_description | https://github.com/flexivrobotics/flexiv_description | 4345ffdffafdd09444564be620d6a577abf906f8 | Apache License 2.0 | `setup/fetch_and_generate.sh`; the Enlight L and Grav descriptions from which the robot assets are generated |
| openpi | https://github.com/Physical-Intelligence/openpi | 215abfb217dbac7d5f1273282331b9b1866c0479 | Apache License 2.0 (`LICENSE`); the repository also carries the Gemma Terms of Use (`LICENSE_GEMMA.txt`) | `setup/setup_model_envs.sh`; the policy server, openpi-client, the reference DROID client |
| pi05_droid checkpoint | gs://openpi-assets/checkpoints/pi05_droid | the bucket's files, checked by MD5 | as for openpi | `setup/fetch_models_and_data.sh`; served by `bridge/policies/servers/serve_pi05_droid.sh` |
| pi05_droid_jointpos_polaris checkpoint | gs://openpi-assets/checkpoints/polaris/pi05_droid_jointpos_polaris | the bucket's files, checked by MD5 | as for openpi | `setup/fetch_models_and_data.sh`; served by `serve_pi05_droid_jointpos_polaris.sh` |
| lap | https://github.com/lihzha/lap | 3958d1466d5b92445b67de7d4202c19608ad4d56 | Apache License 2.0 | `setup/setup_model_envs.sh`; the LAP-3B policy server and LAP's label code (`bridge/scripts/lap_label_parity.py`) |
| openpi, as lap's submodule | https://github.com/Physical-Intelligence/openpi | 3e0325a5e6032a9ab6beef7395fe47ca724980a5 | Apache License 2.0; also `LICENSE_GEMMA.txt` | `setup/setup_model_envs.sh`; part of the lap environment |
| LAP-3B checkpoint | https://huggingface.co/lihzha/LAP-3B | revision 601db9c1ab4bcaf6dddb160c7b2dec589a67b730 | apache-2.0 (model card) | `setup/fetch_models_and_data.sh`; served by `bridge/policies/servers/serve_lap.sh` |
| openvla | https://github.com/openvla/openvla | c8f03f48af692657d3060c19588038c7220e9af9 | MIT License | `setup/setup_openvla_env.sh`; the openvla environment: the policy server (`vla-scripts/deploy.py`), the model classes, the BridgeData V2 transforms |
| dlimp (openvla's fork) | https://github.com/moojink/dlimp_openvla | 040105d256bd28866cc6620621a3d5f7b6b91b46 | none stated in the installed package | `setup/setup_openvla_env.sh`; reads the BridgeData V2 sample (`bridge/scripts/bridge_v2_extract.py`) |
| openvla-7b checkpoint | https://huggingface.co/openvla/openvla-7b | revision 47a0ec7fc4ec123775a391911046cf33cf9ed83f | MIT (model card) | `setup/fetch_models_and_data.sh` (`bridge/scripts/fetch_openvla_7b.py`); served by `bridge/policies/servers/serve_openvla_7b.sh` |
| droid_100 | gs://gresearch/robotics/droid_100 | 1.0.0 | — | `setup/fetch_models_and_data.sh`; recorded DROID episodes for the bridge's checks, replays and fits |
| BridgeData V2 sample | https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/ | 1.0.0, validation shards 0–2 of 128 | none stated in the downloaded files | `setup/fetch_models_and_data.sh` (`bridge/scripts/fetch_bridge_v2_sample.py`); openvla-7b's checks on its training domain |
| DROID raw episodes, metadata and `trajectory.h5` only | gs://gresearch/robotics/droid_raw/1.0.1 | 1.0.1 | — | fetched when run by `bridge/scripts/droid_raw_extrinsics.py` (and read by `droid_cameras.py`); DROID's camera calibrations |
| DROID | https://github.com/droid-dataset/droid | 33ae6a67274f36d2e29525b86f23a56616ef43a7 | — | `setup/fetch_cited_sources.sh`; `bridge/adapters/franka.py` takes from it the Franka joint origins and limits of DROID's robot model and its control law `joint_velocity_to_delta`, written anew; `bridge/configs/alignment.yaml` and `docs/LABELS.md` cite its files |
| bridge_data_robot | https://github.com/rail-berkeley/bridge_data_robot | b841131ecd512bafb303075bd8f8b677e0bf9f1f | `widowx_envs/LICENSE`: MIT License, copyright Robotics and AI Lab @ BAIR; no licence file at the root | `setup/fetch_cited_sources.sh`; the WidowX frame and Euler conventions in `bridge/policies/openvla_7b.py` and `bridge/configs/openvla_bridge.yaml`, which `bridge/tests/test_openvla_wrapper.py` compares with it; `docs/LABELS.md` cites its files |
| interbotix_ros_manipulators | https://github.com/Interbotix/interbotix_ros_manipulators | 834edcbe6b955497d10ebc20ea9242c3f61e8fd1 | BSD 2-Clause | `setup/fetch_cited_sources.sh`; the WidowX 250 S description (`ee_gripper_link`, the finger axis), cited in `docs/LABELS.md` and `bridge/configs/openvla_bridge.yaml` |
| interbotix_ros_toolboxes | https://github.com/Interbotix/interbotix_ros_toolboxes | af96d28bcdf23fccd94a922bd23fb74f8156d914 | BSD 3-Clause | `setup/fetch_cited_sources.sh`; the WidowX 250 S home pose (`mr_descriptions.py`), cited in `docs/LABELS.md` |
| Python packages | PyPI | pinned in `setup/sim_constraints.txt`, `setup/setup_model_envs.sh` and `setup/setup_openvla_env.sh` | each package's own | the setup scripts |

Model credit: pi05_droid and pi05_droid_jointpos_polaris are openpi checkpoints by Physical Intelligence,
https://github.com/Physical-Intelligence/openpi. LAP-3B is the checkpoint of LAP, https://github.com/lihzha/lap.
openvla-7b is the checkpoint of OpenVLA, https://github.com/openvla/openvla.

`bridge/scripts/labels_citations.py --check` compares every file-and-line citation of `docs/LABELS.md` with the
checkouts of the cited repositories under `$DATA_ROOT/third_party/` at the commits above, and with the openvla-7b
checkpoint; its test is skipped while one of them is missing.

## Referenced without being fetched

| item | source | commit | licence | what this repository takes from it |
|---|---|---|---|---|
| mujoco_menagerie | https://github.com/google-deepmind/mujoco_menagerie | 526cc497b73413ecd990200b926be9357c6e6b26 | `robotiq_2f85/LICENSE`: BSD-style, copyright ROS-Industrial | `bridge/configs/alignment.yaml`: one dimension, the flange-to-grasp-centre offset of the Robotiq 2F-85 (0.1558 m) in the `pedestal` alignment profile (the `table_pad` profile uses 0.1564 m, measured on ManiSkill's Robotiq 2F-85) |

## Files derived from third-party code

Each file names its source in its header.

| file | derived from | licence |
|---|---|---|
| `datagen/rl/ppo.py` | ManiSkill 62ff3a5, `examples/baselines/ppo/ppo.py` (copied; the header lists the changes) | Apache License 2.0 |
| `datagen/dp/train_state.py` | ManiSkill 62ff3a5, `examples/baselines/diffusion_policy/train.py` (adapted) | Apache License 2.0 |
| `datagen/dp/train_rgbd.py` | ManiSkill 62ff3a5, `examples/baselines/diffusion_policy/train_rgbd.py` (adapted) | Apache License 2.0 |
| `datagen/motionplanning/enlight_solver.py` | ManiSkill 62ff3a5, `mani_skill/examples/motionplanning/` solvers (subclassed) | Apache License 2.0 |
| `datagen/motionplanning/pick_cube.py` | ManiSkill 62ff3a5, `mani_skill/examples/motionplanning/panda/solutions/pick_cube.py` (its steps) | Apache License 2.0 |
| `datagen/tasks/pick_cube.py` | ManiSkill 62ff3a5, `mani_skill/envs/tasks/tabletop/pick_cube.py` (subclassed) | Apache License 2.0 |
| `datagen/armswap/check_runner.py`, function `droid_client_request` | openpi 215abfb, `examples/droid/main.py` (the request of the reference DROID client, replicated) | Apache License 2.0 |
| `bridge/policies/servers/loopback_serve.py` | openpi 215abfb, `scripts/serve_policy.py` (loads it unmodified and repeats its `main()` with another bind address) | Apache License 2.0 |
| `bridge/policies/servers/loopback_serve.py` | lap 3958d14, `scripts/serve_policy.py` (the same, for the LAP-3B server) | Apache License 2.0 |
| `bridge/adapters/franka.py` | DROID 33ae6a6 (constants and control law, see the table above) | — |
| `bridge/adapters/delta_eef.py` | lap 3958d14, `scripts/real_robot/helpers.py` (`ActionChunkPostProcessor`, `add_euler`, `interpolate_rpy`) and `scripts/real_robot/shared.py` (`get_action_from_response`, `binarize_gripper`), written anew | Apache License 2.0 |
| `bridge/adapters/replay.py` | lap 3958d14, `scripts/real_robot/helpers.py` (`add_euler`, written anew and batched) | Apache License 2.0 |
| `bridge/policies/lap_3b.py` | lap 3958d14, `scripts/real_robot/droid_main.py`, `shared.py` and `helpers.py` (the request of the reference client, replicated) | Apache License 2.0 |
| `bridge/policies/labels.py` | lap 3958d14, the label code of `src/lap/datasets/` (`droid_dataset_transform`, `chunk_actions`, `binarize_gripper_actions`, `invert_gripper_actions`, `euler_diff`) and the quantile normalisation of `src/lap/transforms.py`, written anew in NumPy | Apache License 2.0 |
| `bridge/policies/labels.py` | openpi 215abfb, `src/openpi/training/droid_rlds_dataset.py` (`restructure`, `chunk_actions`), written anew | Apache License 2.0 |
| `bridge/scripts/polaris_checks.py`, function `label_chunk` | openpi 215abfb, `src/openpi/training/droid_rlds_dataset.py` (`chunk_actions`), written anew | Apache License 2.0 |
| `bridge/policies/openvla_7b.py` | openvla c8f03f4, `experiments/robot/bridge/bridgev2_utils.py` (`resize_image`, copied, with its copyright line) and the prompt template of `experiments/robot/openvla_utils.py` | MIT License |
| `bridge/policies/openvla_7b.py` | bridge_data_robot b841131, `widowx_envs/widowx_envs/utils/transformation_utils.py` (the Euler conventions, written after it) | MIT License |
| `bridge/policies/servers/loopback_openvla.py` | openvla c8f03f4, `vla-scripts/deploy.py` (loads it unmodified and subclasses its `OpenVLAServer`) | MIT License |

The generated robot assets (`$DG_ASSETS`, `bridge/assets/`) are produced at setup time from flexiv_description and
from ManiSkill's assets; they are not part of this repository.

## Images and clips

The images and clips in `docs/media/` are rendered from this repository's simulation (frames, clips and GIF previews
of its case gallery and arm-swap gallery). The rendered scenes contain models that the setup scripts fetch (first
table): ManiSkill's table scene and Panda arm, the bowl and objects of ManiSkill's YCB download, the Robotiq 2F-85 of
ManiSkill-Robotiq_2F, and the Enlight L and Grav generated from flexiv_description. The arm-swap and open-loop clips
show the actions and predictions of pi05_droid and pi05_droid_jointpos_polaris (model credit above).
