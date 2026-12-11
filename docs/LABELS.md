# Label cards

One card per model wrapped in `bridge/policies/`. A card says which recorded signal the model's action labels are
built from:

- **State-type:** the label is built from an OBSERVED state.
- **Command-type:** the label is built from a COMMAND sent to the source robot's controller.

Each card also records chunk length, control rate, frames and rotation convention, gripper convention,
normalisation, the reference client with its open-loop horizon, and the inputs the model needs.

Every claim cites the third-party code as `repo:path:line` (backticks), at these commits. The citations are checked
by `python -m bridge.scripts.labels_citations --check`: each one must be the line of an anchor that the script finds
in the checkout at the pinned commit.

| repo | source | commit |
|---|---|---|
| `openpi` | https://github.com/Physical-Intelligence/openpi | 215abfb |
| `droid` | https://github.com/droid-dataset/droid | 33ae6a6 |
| `lap` | https://github.com/lihzha/lap | 3958d14 |
| `openvla` | https://github.com/openvla/openvla | c8f03f4 |
| `bdr` | bridge_data_robot, the WidowX stack of openvla's BridgeData V2 client: https://github.com/rail-berkeley/bridge_data_robot | b841131 |
| `ibx_arm` | interbotix_ros_manipulators, arm descriptions only: https://github.com/Interbotix/interbotix_ros_manipulators | 834edcb (the commit of the install script that bridge_data_robot's Dockerfile fetches) |
| `ibx_tb` | interbotix_ros_toolboxes, `mr_descriptions.py` only: https://github.com/Interbotix/interbotix_ros_toolboxes | af96d28 (main; that install script clones it without a pin) |
| `openvla_ckpt` | the checkpoint openvla/openvla-7b: https://huggingface.co/openvla/openvla-7b | 47a0ec7fc4ec123775a391911046cf33cf9ed83f |

Numbers in the openvla card come from `bridge/scripts/openvla_bridge_eval.py`
(`$DATA_ROOT/eval/openvla_bridge/openvla_bridge_eval.json`).

## How DROID recorded its signals (common to the three DROID cards)

**Collection loop.** DROID's collection loop runs four steps per control period:

1. observe (`droid:droid/trajectory_utils/misc.py:75`);
2. compute the action and sleep until the control period ends (`droid:droid/trajectory_utils/misc.py:92`);
3. step the robot (`droid:droid/trajectory_utils/misc.py:107`);
4. save the pair (observation, action) (`droid:droid/trajectory_utils/misc.py:113`).

The control rate is 15 Hz (`droid:droid/robot_env.py:31`). Teleoperation used the default action space,
Cartesian velocity (`droid:droid/robot_env.py:16`).

**The command.** Stepping turns the command into `action_dict` (`droid:droid/franka/robot.py:47`), using the robot
state read at send time (`droid:droid/franka/robot.py:194`). It then sends `action_dict["joint_position"]` to the
Franka's joint impedance controller (`droid:droid/franka/robot.py:49`).

The `action_dict` fields are COMMANDS:

- `cartesian_position` = the commanded delta added to the state read at send time
  (`droid:droid/franka/robot.py:218`);
- `joint_velocity` = IK of the Cartesian velocity command (`droid:droid/franka/robot.py:227`);
- `joint_position` = delta + state read at send time (`droid:droid/franka/robot.py:231`);
- `gripper_position` = the trigger command clipped to [0, 1] (`droid:droid/franka/robot.py:209`).

The delta of a joint velocity v is 0.2·v rad, scaled down when max|v| > 1
(`droid:droid/robot_ik/robot_ik_solver.py:88`, `droid:droid/robot_ik/robot_ik_solver.py:98`,
`droid:droid/robot_ik/robot_ik_solver.py:10`). The `observation` fields (`joint_position`, `cartesian_position`,
`gripper_position`) are OBSERVED states.

**Timing.** The command computed from observation t is sent when observation t+1 is taken. On droid_100,
`act_joint_position[t] - delta(v_t)` equals `q[t+1]`, with an rms of 0.67–1.36 mrad per joint, against 8–15 mrad
when compared with `q[t]`. So the command acts on the state at t+1, and its effect first shows at t+2.

## pi05_droid: command-type

- **Label signal:**
  - `action_dict` `joint_velocity` (7) and `action_dict` `gripper_position` (1).
  - The openpi docs: "joint velocity actions in the first 7 dimensions and gripper actions in the 8th"
    (`openpi:docs/norm_stats.md:69`).
  - openpi's DROID loader reads the same fields when it is configured for velocity
    (`openpi:src/openpi/training/droid_rlds_dataset.py:123`, `openpi:src/openpi/training/droid_rlds_dataset.py:125`).
- **Type:** command-type. Both fields are `action_dict` commands, and the joint velocity is IK of the
  teleoperator's Cartesian velocity.
- **Chunk:** 15 (`openpi:src/openpi/training/config.py:631`); the reference client executes 8
  (`openpi:examples/droid/main.py:42`).
- **Control rate:** 15 Hz (`openpi:examples/droid/main.py:23`).
- **Frames:** joint space (Franka joint velocities in rad/s-equivalent units, converted to a joint delta by
  `joint_velocity_to_delta`); no Cartesian frame and no rotation convention.
- **Gripper:** in [0, 1], 0 = fully open, 1 = fully closed (`openpi:docs/norm_stats.md:66`). The client binarises
  the output at 0.5 (`openpi:examples/droid/main.py:141`).
- **Normalisation:**
  - quantile normalisation (`openpi:src/openpi/training/config.py:187`);
  - normalise (`openpi:src/openpi/transforms.py:145`) and un-normalise (`openpi:src/openpi/transforms.py:175`)
    with the `droid` norm-stats asset (`openpi:src/openpi/training/config.py:633`);
  - the client clips the executed velocities to [-1, 1] (`openpi:examples/droid/main.py:149`).
- **Reference client:** `examples/droid/main.py` on `RobotEnv(action_space="joint_velocity")`
  (`openpi:examples/droid/main.py:80`); open-loop horizon 8.
- **Inputs, one frame each, no history:**
  - exterior image 1, left stereo stream (`openpi:examples/droid/main.py:120`, `openpi:examples/droid/main.py:203`);
  - wrist image (`openpi:examples/droid/main.py:123`);
  - alpha dropped, then BGR to RGB (`openpi:examples/droid/main.py:214`, `openpi:examples/droid/main.py:219`);
  - both resized with padding to 224 x 224;
  - joint position (`openpi:examples/droid/main.py:124`);
  - gripper position (`openpi:examples/droid/main.py:125`);
  - prompt (`openpi:examples/droid/main.py:126`).
  - Model side:
    - state = [joint position, gripper] (`openpi:src/openpi/policies/droid_policy.py:40`);
    - images (base, wrist, a zero image for the third slot) (`openpi:src/openpi/policies/droid_policy.py:50`);
    - the output keeps the first 8 dimensions (`openpi:src/openpi/policies/droid_policy.py:81`).
  - openpi's DROID loader samples exterior camera 1 or 2 at random
    (`openpi:src/openpi/training/droid_rlds_dataset.py:132`).
- **Bridge:** `bridge/policies/pi05_droid.py`, adapter `virtual_franka` (velocity form).

## lap_3b: arm state-type, gripper command-type

- **Label signal:**
  - `droid_dataset_transform` (`lap:src/lap/datasets/utils/transforms.py:757`) takes the OBSERVED
    `cartesian_position` (`lap:src/lap/datasets/utils/transforms.py:758`);
  - and the `action_dict` `gripper_position` COMMAND, inverted and binarised at 0.5
    (`lap:src/lap/datasets/utils/transforms.py:772`);
  - into `trajectory["action"]` (`lap:src/lap/datasets/utils/transforms.py:782`).
  - `chunk_actions` (`lap:src/lap/datasets/base_dataset.py:387`) takes windows of H+1 poses with last-value padding
    (`lap:src/lap/datasets/base_dataset.py:413`), and builds three parts:
    - position: p[t+k] - p[t] in the base frame, k = 1..H (`lap:src/lap/datasets/base_dataset.py:417`);
    - rotation: `euler_diff` (`lap:src/lap/datasets/utils/rotation_utils.py:453`), which "computes angles_rel such
      that R(angles2) @ R(angles_rel) = R(angles1)" (`lap:src/lap/datasets/utils/rotation_utils.py:456`): the body-frame
      rotation from the pose at t to the pose at t+k, as Euler angles;
    - gripper: the command at t+k-1.
  - `bridge/scripts/lap_label_parity.py` runs these two functions unchanged on droid_100;
    `bridge/policies/labels.py` (`lap_label_chunks`) computes the same chunks with NumPy.
- **Type:** the arm is state-type (observed poses), so adding a label chunk to the observed pose at t gives back the
  observed poses at t+1..t+8, the executed part (`bridge/tests/test_policies.py` checks this inversion through
  `delta_eef`). The gripper is command-type.
- **Chunk:** H = 16 (`lap:src/lap/training/config.py:613`, config `lap`, `lap:src/lap/training/config.py:609`). The
  reference client executes 8 (`lap:scripts/real_robot/shared.py:53`).
- **Control rate:** 15 Hz for DROID (`lap:src/lap/datasets/utils/configs.py:457`).
- **Frames:**
  - DROID's base frame and its extrinsic "xyz" Euler angles of panda_link8;
  - the state rotation goes in as rot6d from scipy "xyz", using the first two COLUMNS of the matrix
    (`lap:scripts/real_robot/helpers.py:10`, `lap:scripts/real_robot/shared.py:133`).
- **Gripper:**
  - label and state are inverted, so 1 = open, and binarised at 0.5 (`lap:src/lap/datasets/utils/transforms.py:768`);
  - the DROID client builds the gripper observation the same way (`lap:scripts/real_robot/droid_main.py:24`,
    called at `lap:scripts/real_robot/shared.py:100`);
  - the base class passes it through unchanged (`lap:scripts/real_robot/shared.py:136`).
- **Normalisation:**
  - `NormalizeActionAndProprio` (`lap:src/lap/transforms.py:292`) with `bounds_q99`
    (`lap:src/lap/datasets/utils/helpers.py:36`);
  - clip to [-1, 1] (`lap:src/lap/transforms.py:419`);
  - quantile un-normalisation (`lap:src/lap/transforms.py:271`).
- **Reference client:** `scripts/real_robot/droid_main.py` with `shared.py` and `helpers.py`. It converts the
  response with `ActionChunkPostProcessor` (`lap:scripts/real_robot/helpers.py:114`); open-loop horizon 8.
- **Inputs, one frame each, no history:**
  - `base_0_rgb` = exterior image 1, left stream (`lap:scripts/real_robot/droid_main.py:19`,
    `lap:src/lap/datasets/utils/configs.py:210`, `lap:scripts/real_robot/shared.py:170`);
  - `left_wrist_0_rgb` = the wrist image rotated by 180 degrees (`lap:scripts/real_robot/shared.py:180`,
    `lap:scripts/real_robot/shared.py:125`, `lap:scripts/real_robot/shared.py:143`), because training rotates
    DROID's wrist images (`lap:src/lap/datasets/robot/droid_dataset.py:32`);
  - alpha dropped, then BGR to RGB (`lap:scripts/real_robot/shared.py:140`, `lap:scripts/real_robot/shared.py:141`);
  - resized with padding to 224 x 224 (`lap:scripts/real_robot/shared.py:144`);
  - state = [xyz, rot6d, gripper] (`lap:scripts/real_robot/shared.py:174`);
  - prompt (`lap:scripts/real_robot/shared.py:177`).
- **Bridge:** `bridge/policies/lap_3b.py`, adapter `delta_eef` (`bridge/adapters/delta_eef.py`).
- **Server:** `bridge/policies/servers/serve_lap.sh`, the loopback launcher `loopback_serve.py` around LAP's
  `scripts/serve_policy.py`.

## openvla: arm state-type, gripper command-type

The checkpoint is openvla/openvla-7b. The bridge uses its BridgeData V2 statistics, unnorm_key `bridge_orig`
(`openvla:experiments/robot/bridge/run_bridgev2_eval.py:87`). The checkpoint's norm_stats has 25 keys and none is
`droid` (`norm_stats_keys` in `openvla_bridge_eval.json`), so there is no second card for `droid_baseact_transform`.
DROID was still part of the training data. The first 70% of training used a mixture that includes it
(`openvla:prismatic/conf/vla.py:130`, `openvla:prismatic/vla/datasets/rlds/oxe/mixtures.py:137`); the final mixture
leaves it out (`openvla:prismatic/conf/vla.py:132`, `openvla:prismatic/vla/datasets/rlds/oxe/mixtures.py:168`). The 25
keys are exactly the final mixture's datasets (`training_mixtures` in `openvla_bridge_eval.json`).

- **Label signal:** BridgeData V2's observed state `observation/state` = [x, y, z, roll, pitch, yaw, gripper] for the
  arm; the recorded gripper command for the gripper.
  - The standardize function registered for `bridge_orig` (`openvla:prismatic/vla/datasets/rlds/oxe/transforms.py:847`)
    is `bridge_orig_dataset_transform` (`openvla:prismatic/vla/datasets/rlds/oxe/transforms.py:61`). It drops the
    first step, whose action is all zero (`openvla:prismatic/vla/datasets/rlds/oxe/transforms.py:65`), binarises the
    gripper command (`openvla:prismatic/vla/datasets/rlds/oxe/transforms.py:79`) and relabels
    (`openvla:prismatic/vla/datasets/rlds/oxe/transforms.py:83`).
  - `relabel_bridge_actions` sets the six arm numbers to `state[t+1, :6] - state[t, :6]`
    (`openvla:prismatic/vla/datasets/rlds/utils/data_utils.py:168`), drops the last step
    (`openvla:prismatic/vla/datasets/rlds/utils/data_utils.py:169`) and keeps the gripper command
    (`openvla:prismatic/vla/datasets/rlds/utils/data_utils.py:170`).
- **Type:** the arm labels are state-type (differences of REACHED states); the gripper label is command-type (the
  recorded command, binarised).
  - On the BridgeData V2 sample (161 episodes, 5537 labels; `bridge/scripts/bridge_v2_extract.py` runs openvla's
    own transform unchanged), the labels equal the state differences exactly, and label i belongs to step i + 1 in
    every episode.
  - Adding the labels to the state reproduces the reached state within 1.9e-9 m and 3.0e-8 rad on all 5537 steps
    (float32; check: within 1e-4 m and 1e-3 rad).
- **Representation:** [dx, dy, dz, droll, dpitch, dyaw, gripper], component-wise differences of the position (m) and
  of the three Euler angles (rad), in the WidowX base frame. No Euler wrap-around occurs in the sample; the
  checkpoint's min/max of about ±6.28 rad show that the full dataset has some.
- **Chunk:** 1. Training uses an observation window of 1 step and no further action steps per sample
  (`openvla:prismatic/vla/datasets/datasets.py:103`, `openvla:prismatic/vla/datasets/datasets.py:104`); the model
  generates one token per action dimension (`openvla:prismatic/extern/hf/modeling_prismatic.py:518`).
- **Control rate:** 5 Hz (`openvla:experiments/robot/bridge/run_bridgev2_eval.py:71`).
- **Frames and rotation** (bridge_data_robot, the WidowX stack that openvla's BridgeData V2 client talks to):
  - the state is `transform2state` of the tool pose (`bdr:widowx_envs/widowx_envs/base/robot_base_env.py:278`),
    computed by forward kinematics with interbotix's description
    (`bdr:widowx_envs/widowx_controller/src/widowx_controller/widowx_controller.py:359`);
  - its home matrix M is the pose of `ee_gripper_link`
    (`ibx_tb:interbotix_xs_toolbox/interbotix_xs_modules/src/interbotix_xs_modules/mr_descriptions.py:123`). The URDF
    puts that link 27.6 mm beyond the finger frame along the gripper axis
    (`ibx_arm:interbotix_ros_xsarms/interbotix_xsarm_descriptions/urdf/wx250s.urdf.xacro:516`), and the fingers slide
    along y (`ibx_arm:interbotix_ros_xsarms/interbotix_xsarm_descriptions/urdf/wx250s.urdf.xacro:432`);
  - the Euler angles are those of R_ee @ default_rot^T (`bdr:widowx_envs/widowx_envs/utils/transformation_utils.py:133`),
    with R = Rz Ry Rx (`bdr:widowx_envs/widowx_envs/utils/transformation_utils.py:90`): extrinsic x-y-z, RELATIVE to
    the default rotation. So R_ee = E(euler) @ default_rot (`bdr:widowx_envs/widowx_envs/utils/transformation_utils.py:139`);
  - default_rot is DEFAULT_ROTATION (`bdr:widowx_envs/widowx_controller/src/widowx_controller/widowx_controller.py:44`)
    turned by the workspace angle (`bdr:widowx_envs/widowx_controller/src/widowx_controller/widowx_controller.py:203`),
    which is 0 by default (`bdr:widowx_envs/widowx_envs/base/robot_base_env.py:141`). At zero angles the tool x axis
    points down;
  - data evidence (`frame_evidence` in `openvla_bridge_eval.json`): over 129 grasps, the tool displacement in the 3
    steps before the gripper closes lies 27 deg (median) from the tool x axis under this convention, and 87 deg if
    the default rotation is left out. The Euler order cannot be identified this way (intrinsic order: 28 deg); it is
    taken from the code;
  - the WidowX controller executes the six numbers differently from the label definition: as a rotation E(a) in
    world axes about the tool point (`bdr:widowx_envs/widowx_envs/utils/transformation_utils.py:144`,
    `bdr:widowx_envs/widowx_envs/base/robot_base_env.py:184`), applied to the previous TARGET pose
    (`bdr:widowx_envs/widowx_envs/base/robot_base_env.py:185`). For oracle labels the executed rotation differs from
    the reached one by 0.33 deg (median), 2.8 deg (p95) and 27.6 deg (max).
- **Gripper:**
  - 1 = open. Commands above 0.95 count as open and below 0.05 as closed; values in between take the value of the
    first fully open or fully closed command after them (`openvla:prismatic/vla/datasets/rlds/utils/data_utils.py:127`);
  - not normalised (`openvla:prismatic/vla/datasets/rlds/oxe/materialize.py:39`);
  - the WidowX's binary gripper closes below 0.5 (`bdr:widowx_envs/widowx_envs/base/robot_base_env.py:231`).
- **Normalisation:**
  - BOUNDS_Q99 (`openvla:prismatic/vla/datasets/datasets.py:99`): 2 (x - q01) / (q99 - q01) - 1, clipped to [-1, 1]
    (`openvla:prismatic/vla/datasets/rlds/utils/data_utils.py:90`), for the six arm numbers only;
  - 256 uniform bins on [-1, 1] (`openvla:prismatic/vla/action_tokenizer.py:31`, `openvla_ckpt:config.json:19`);
    the bin centres are un-normalised with the `bridge_orig` q01/q99
    (`openvla:prismatic/extern/hf/modeling_prismatic.py:532`, `openvla_ckpt:config.json:896`);
  - 10.4% of the sample's labels lie outside q01/q99 in at least one number and are clipped; in position the bins are
    0.22-0.32 mm wide.
- **Reference client:** `experiments/robot/bridge/run_bridgev2_eval.py`, open-loop horizon 1. Every 5 Hz step it
  preprocesses the image (`openvla:experiments/robot/bridge/run_bridgev2_eval.py:141`), calls the model once
  (`openvla:experiments/robot/bridge/run_bridgev2_eval.py:144`) and executes that action
  (`openvla:experiments/robot/bridge/run_bridgev2_eval.py:160`). center_crop must be off
  (`openvla:experiments/robot/bridge/run_bridgev2_eval.py:84`).
- **Inputs:**
  - **Image:** one third-person image, BridgeData V2's `image_0`, the "primary" camera
    (`openvla:prismatic/vla/datasets/rlds/oxe/configs.py:80`); no wrist camera.
    - JPEG round trip (`openvla:experiments/robot/bridge/bridgev2_utils.py:110`), then a lanczos3 resize with
      antialias (`openvla:experiments/robot/bridge/bridgev2_utils.py:112`) to 224 x 224
      (`openvla:experiments/robot/robot_utils.py:57`);
    - the processor then resizes naively (`openvla_ckpt:config.json:11`), which is a no-op at 224.
  - **State:** not an input. The dataset config builds a proprio vector
    (`openvla:prismatic/vla/datasets/rlds/oxe/configs.py:82`), but the server passes only the prompt and the image to
    the model (`openvla:vla-scripts/deploy.py:104`).
  - **Prompt:** the template at `openvla:experiments/robot/openvla_utils.py:163`, which embeds the lower-cased
    instruction (`PROMPT` in `bridge/policies/openvla_7b.py` holds the same string), with greedy decoding
    (`openvla:experiments/robot/openvla_utils.py:169`).
- **Server:**
  - `vla-scripts/deploy.py` binds all interfaces by default (`openvla:vla-scripts/deploy.py:120`). It loads the
    checkpoint's own Python files (`trust_remote_code=True`, `openvla:vla-scripts/deploy.py:77`) with flash-attention 2
    (`openvla:vla-scripts/deploy.py:67`).
  - The bridge launches it through `bridge/policies/servers/loopback_openvla.py` (`serve_openvla_7b.sh`): loopback
    only, openvla's GitHub copies of the same files (identical to the checkpoint's; `processing_prismatic.py` differs
    in blank lines only), SDPA attention.
- **Bridge:** `bridge/policies/openvla_7b.py`.
  - Conversion: target = state + label, component-wise, then R = E(euler) @ DEFAULT_ROTATION.
  - Canonical TCP = `ee_gripper_link`, with z_tcp = x_ee.
  - The base and tip alignment are set in `bridge/configs/openvla_bridge.yaml`.

## pi05_droid_jointpos_polaris: command-type

- **Label signal:**
  - `action_dict` `joint_position` (7) and `action_dict` `gripper_position` (1)
    (`openpi:src/openpi/training/droid_rlds_dataset.py:121`, `openpi:src/openpi/training/droid_rlds_dataset.py:125`),
    because the config sets the JOINT_POSITION action space (`openpi:src/openpi/training/misc/polaris_config.py:52`).
- **Type:** command-type. `action_dict` `joint_position` is the commanded joint target, delta + the state read at
  send time (`droid:droid/franka/robot.py:231`): DROID's command, not an observed state.
- **What the server returns:** ABSOLUTE joint targets.
  - On the way in, the joint dimensions become relative to the state's joint position
    (`openpi:src/openpi/training/config.py:403`, `openpi:src/openpi/training/config.py:405`,
    `openpi:src/openpi/training/config.py:407`); the gripper stays absolute (mask 7 joints, then the gripper).
  - On the way out, the state is added back (`openpi:src/openpi/training/config.py:408`,
    `openpi:src/openpi/transforms.py:241`).
- **Chunk:** 15 (`openpi:src/openpi/training/misc/polaris_config.py:31`); past an episode's end the last action is
  repeated (`openpi:src/openpi/training/droid_rlds_dataset.py:173`, `openpi:src/openpi/training/droid_rlds_dataset.py:188`).
- **Control rate:** 15 Hz (DROID's, `droid:droid/robot_env.py:31`).
- **Frames:** joint space, Franka joint positions in rad; no Cartesian frame and no rotation convention.
- **Gripper:** in [0, 1], 0 = fully open, 1 = fully closed, absolute, as for pi05_droid.
- **Normalisation:**
  - quantile normalisation (`openpi:src/openpi/training/config.py:187`), applied to the relative joint targets;
  - normalise (`openpi:src/openpi/transforms.py:145`) and un-normalise (`openpi:src/openpi/transforms.py:175`), no
    clipping, with the checkpoint's own `droid` norm-stats asset (`openpi:src/openpi/training/misc/polaris_config.py:35`).
- **Reference client:** none for this config in openpi@215abfb.
  - `examples/droid/main.py` drives joint velocities (`openpi:examples/droid/main.py:80`) and clips every dimension to
    [-1, 1] (`openpi:examples/droid/main.py:149`); clipping changes absolute joint targets outside that range.
  - The bridge executes the chunk as DROID's `RobotEnv(action_space="joint_position")` does: each element is the
    desired joint position of one 15 Hz step (`droid:droid/franka/robot.py:240`, `droid:droid/franka/robot.py:49`), not clipped.
  - The gripper is binarised at 0.5 as `main.py` does (`openpi:examples/droid/main.py:141`).
  - Open-loop horizon 8, `main.py`'s (`openpi:examples/droid/main.py:42`).
- **Inputs:** the same as pi05_droid's, through the same DroidInputs transform
  (`openpi:src/openpi/training/config.py:399`): exterior image 1 (left stereo) and the wrist image, each resized
  with padding to 224 x 224, joint position, gripper position and the prompt.
- **Bridge:** `bridge/policies/pi05_droid_jointpos_polaris.py`, adapter `virtual_franka` in the absolute-target
  form (`VirtualFranka.apply_target`, q_v <- q_v + gain (q_target - q_v)).
- **Server:** `bridge/policies/servers/serve_pi05_droid_jointpos_polaris.sh`, the same loopback launcher as
  pi05_droid.
