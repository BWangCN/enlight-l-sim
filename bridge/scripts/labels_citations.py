#!/usr/bin/env python3
"""Resolves and checks the file-and-line citations of docs/LABELS.md against the installed code.

    python -m bridge.scripts.labels_citations            # resolve every anchor, print `repo:path:line`, write JSON
    python -m bridge.scripts.labels_citations --check    # also check every citation in docs/LABELS.md

Each card in docs/LABELS.md cites code as `repo:path:line`. REGISTRY below lists, for every cited line, an anchor: a
verbatim piece of the line (optionally the n-th occurrence after another anchor). The script checks the commit
of each installed checkout, finds every anchor's line and, with --check, that every citation in docs/LABELS.md is
the resolved line of some anchor in the same file (so no citation in docs/LABELS.md points at a line nobody checked).
Writes $DATA_ROOT/eval/labels/labels_citations.json.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])
LABELS_MD = PROJECT_ROOT / "docs/LABELS.md"

# repo -> (root, pinned commit or None for downloaded single files, {cited path: local path})
REPOS = {
    "openpi": (DATA_ROOT / "third_party/openpi", "215abfb", {}),
    "lap": (DATA_ROOT / "third_party/lap", "3958d14", {}),
    "droid": (DATA_ROOT / "third_party/droid", "33ae6a6", {}),
    # openvla@c8f03f4; the WidowX stack openvla's BridgeData V2 client talks to, bridge_data_robot@b841131; the
    # interbotix files its forward kinematics uses (sparse clones: arm descriptions @834edcb as pinned by
    # bridge_data_robot's Dockerfile, toolboxes @af96d28, unpinned there); the checkpoint openvla/openvla-7b@47a0ec7
    "openvla": (DATA_ROOT / "third_party/openvla", "c8f03f4", {}),
    "bdr": (DATA_ROOT / "third_party/bridge_data_robot", "b841131", {}),
    "ibx_arm": (DATA_ROOT / "third_party/interbotix/interbotix_ros_manipulators", "834edcb", {}),
    "ibx_tb": (DATA_ROOT / "third_party/interbotix/interbotix_ros_toolboxes", "af96d28", {}),
    "openvla_ckpt": (DATA_ROOT / "checkpoints/openvla_7b/47a0ec7fc4ec123775a391911046cf33cf9ed83f", None, {}),
}

# (key, repo, path, anchor, nth occurrence (1-based), after = (anchor, nth) or None)
REGISTRY = [
    # ---- pi05_droid: openpi@215abfb, DROID@33ae6a6
    ("pi05.label_jv", "openpi", "src/openpi/training/droid_rlds_dataset.py", 'else traj["action_dict"]["joint_velocity"]', 1, None),
    ("pi05.label_grip", "openpi", "src/openpi/training/droid_rlds_dataset.py", 'traj["action_dict"]["gripper_position"],', 1, None),
    ("pi05.space_default", "openpi", "src/openpi/training/droid_rlds_dataset.py", "action_space: DroidActionSpace = DroidActionSpace.JOINT_POSITION,", 1, None),
    ("pi05.ext_random", "openpi", "src/openpi/training/droid_rlds_dataset.py", "tf.random.uniform(shape=[]) > 0.5,", 1, None),
    ("pi05.chunk", "openpi", "src/openpi/training/droid_rlds_dataset.py", "def chunk_actions(traj):", 1, None),
    ("pi05.chunk_pad", "openpi", "src/openpi/training/droid_rlds_dataset.py", "action_chunk_indices = tf.minimum(action_chunk_indices, traj_len - 1)", 1, None),
    ("pi05.cfg", "openpi", "src/openpi/training/config.py", 'name="pi05_droid",', 1, None),
    ("pi05.h15", "openpi", "src/openpi/training/config.py", "model=pi0_config.Pi0Config(action_horizon=15, pi05=True),", 1, None),
    ("pi05.asset", "openpi", "src/openpi/training/config.py", 'assets=AssetsConfig(asset_id="droid"),', 1, ('name="pi05_droid",', 1)),
    ("pi05.quantile", "openpi", "src/openpi/training/config.py", "use_quantile_norm=model_config.model_type != ModelType.PI0,", 1, None),
    ("pi05.delta_mask", "openpi", "src/openpi/training/config.py", "delta_action_mask = _transforms.make_bool_mask(7, -1)", 1, None),
    ("pi05.nq", "openpi", "src/openpi/transforms.py", "return (x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0", 1, None),
    ("pi05.unq", "openpi", "src/openpi/transforms.py", "def _unnormalize_quantile", 1, None),
    ("pi05.doc_jv", "openpi", "docs/norm_stats.md", "For DROID, we use the original DROID action configuration, with joint velocity actions", 1, None),
    ("pi05.doc_grip", "openpi", "docs/norm_stats.md", "Gripper positions are in [0.0, 1.0], with 0.0 corresponding to fully open", 1, None),
    ("pi05.client_hz", "openpi", "examples/droid/main.py", "DROID_CONTROL_FREQUENCY = 15", 1, None),
    ("pi05.client_olh", "openpi", "examples/droid/main.py", "open_loop_horizon: int = 8", 1, None),
    ("pi05.client_env", "openpi", "examples/droid/main.py", 'env = RobotEnv(action_space="joint_velocity", gripper_action_space="position")', 1, None),
    ("pi05.client_ext", "openpi", "examples/droid/main.py", '"observation/exterior_image_1_left": image_tools.resize_with_pad(', 1, None),
    ("pi05.client_wrist", "openpi", "examples/droid/main.py", '"observation/wrist_image_left": image_tools.resize_with_pad(curr_obs["wrist_image"], 224, 224),', 1, None),
    ("pi05.client_q", "openpi", "examples/droid/main.py", '"observation/joint_position": curr_obs["joint_position"],', 1, None),
    ("pi05.client_g", "openpi", "examples/droid/main.py", '"observation/gripper_position": curr_obs["gripper_position"],', 1, None),
    ("pi05.client_prompt", "openpi", "examples/droid/main.py", '"prompt": instruction,', 1, None),
    ("pi05.client_bin", "openpi", "examples/droid/main.py", "if action[-1].item() > 0.5:", 1, None),
    ("pi05.client_clip", "openpi", "examples/droid/main.py", "action = np.clip(action, -1, 1)", 1, None),
    ("pi05.client_left", "openpi", "examples/droid/main.py", "# The model is only trained on left stereo cams, so we only feed those.", 1, None),
    ("pi05.client_alpha", "openpi", "examples/droid/main.py", "wrist_image = wrist_image[..., :3]", 1, None),
    ("pi05.client_bgr", "openpi", "examples/droid/main.py", "wrist_image = wrist_image[..., ::-1]", 1, None),
    ("pi05.inputs_state", "openpi", "src/openpi/policies/droid_policy.py", 'state = np.concatenate([data["observation/joint_position"], gripper_pos])', 1, None),
    ("pi05.inputs_images", "openpi", "src/openpi/policies/droid_policy.py", "images = (base_image, wrist_image, np.zeros_like(base_image))", 1, None),
    ("pi05.outputs", "openpi", "src/openpi/policies/droid_policy.py", 'return {"actions": np.asarray(data["actions"][..., :8])}', 1, None),
    ("droid.env_default", "droid", "droid/robot_env.py", 'def __init__(self, action_space="cartesian_velocity", gripper_action_space=None, camera_kwargs={}, do_reset=True):', 1, None),
    ("droid.env_hz", "droid", "droid/robot_env.py", "self.control_hz = 15", 1, None),
    ("droid.loop_obs", "droid", "droid/trajectory_utils/misc.py", "obs = env.get_observation()", 1, ('control_timestamps = {"step_start": time_ms()}', 1)),
    ("droid.loop_sleep", "droid", "droid/trajectory_utils/misc.py", "sleep_left = (1 / env.control_hz) - (comp_time / 1000)", 1, None),
    ("droid.loop_step", "droid", "droid/trajectory_utils/misc.py", "action_info = env.step(action)", 1, None),
    ("droid.loop_save", "droid", "droid/trajectory_utils/misc.py", 'timestep = {"observation": obs, "action": action_info}', 1, None),
    ("droid.update", "droid", "droid/franka/robot.py", "action_dict = self.create_action_dict(command, action_space=action_space, gripper_action_space=gripper_action_space)", 1, None),
    ("droid.send", "droid", "droid/franka/robot.py", 'self.update_joints(action_dict["joint_position"], velocity=False, blocking=blocking)', 1, None),
    ("droid.cad", "droid", "droid/franka/robot.py", "def create_action_dict(self, action, action_space, gripper_action_space=None, robot_state=None):", 1, None),
    ("droid.cad_state", "droid", "droid/franka/robot.py", "robot_state = self.get_robot_state()[0]", 1, ("def create_action_dict(", 1)),
    ("droid.cad_grip", "droid", "droid/franka/robot.py", 'action_dict["gripper_position"] = float(np.clip(action[-1], 0, 1))', 1, None),
    ("droid.cad_cart", "droid", "droid/franka/robot.py", 'action_dict["cartesian_position"] = add_poses(', 1, None),
    ("droid.cad_jv", "droid", "droid/franka/robot.py", 'action_dict["joint_velocity"] = self._ik_solver.cartesian_velocity_to_joint_velocity(', 1, None),
    ("droid.cad_jp_cart", "droid", "droid/franka/robot.py", 'action_dict["joint_position"] = (joint_delta + np.array(robot_state["joint_positions"])).tolist()', 1, None),
    ("droid.cad_jp_joint", "droid", "droid/franka/robot.py", 'action_dict["joint_position"] = (joint_delta + np.array(robot_state["joint_positions"])).tolist()', 2, None),
    ("droid.cad_jp_abs", "droid", "droid/franka/robot.py", 'action_dict["joint_position"] = action[:-1]', 1, None),
    ("droid.jv2d", "droid", "droid/robot_ik/robot_ik_solver.py", "def joint_velocity_to_delta(self, joint_velocity):", 1, None),
    ("droid.jv2d_scale", "droid", "droid/robot_ik/robot_ik_solver.py", "joint_delta = joint_velocity * self.max_joint_delta", 1, None),
    ("droid.max_delta", "droid", "droid/robot_ik/robot_ik_solver.py", "self.relative_max_joint_delta = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2])", 1, None),
    # ---- lap_3b: lap@3958d14
    ("lap.ddt", "lap", "src/lap/datasets/utils/transforms.py", "def droid_dataset_transform(trajectory: dict[str, Any]) -> dict[str, Any]:", 1, None),
    ("lap.ddt_cart", "lap", "src/lap/datasets/utils/transforms.py", 'cartesian = tf.cast(trajectory["observation"]["cartesian_position"], tf.float32)', 1, ("def droid_dataset_transform(", 1)),
    ("lap.ddt_grip", "lap", "src/lap/datasets/utils/transforms.py", 'invert_gripper_actions(trajectory["action_dict"]["gripper_position"]), threshold=0.5', 1, ("def droid_dataset_transform(", 1)),
    ("lap.ddt_action", "lap", "src/lap/datasets/utils/transforms.py", 'trajectory["action"] = tf.concat(', 1, ("def droid_dataset_transform(", 1)),
    ("lap.chunk", "lap", "src/lap/datasets/base_dataset.py", 'def chunk_actions(self, traj, action_horizon: int, action_key: str = "actions"):', 1, None),
    ("lap.chunk_win", "lap", "src/lap/datasets/base_dataset.py", "window_size=action_horizon + 1,", 1, ("def chunk_actions(self", 1)),
    ("lap.chunk_pos", "lap", "src/lap/datasets/base_dataset.py", "traj[action_key][:, 1:, :3] - traj[action_key][:, 0:1, :3],", 1, None),
    ("lap.euler_diff", "lap", "src/lap/datasets/utils/rotation_utils.py", "def euler_diff(angles1: tf.Tensor, angles2: tf.Tensor) -> tf.Tensor:", 1, None),
    ("lap.euler_diff_doc", "lap", "src/lap/datasets/utils/rotation_utils.py", "Computes angles_rel such that R(angles2) @ R(angles_rel) = R(angles1)", 1, None),
    ("lap.cfg", "lap", "src/lap/training/config.py", 'name="lap",', 1, None),
    ("lap.h16", "lap", "src/lap/training/config.py", "action_horizon=16,", 1, ('name="lap",', 1)),
    ("lap.freq", "lap", "src/lap/datasets/utils/configs.py", '"control_frequency": 15,', 1, ('"droid": {', 2)),
    ("lap.norm", "lap", "src/lap/transforms.py", "class NormalizeActionAndProprio(DataTransformFn):", 1, None),
    ("lap.norm_clip", "lap", "src/lap/transforms.py", "traj[self.action_key] = _clip(scaled, -1.0, 1.0)", 1, None),
    ("lap.unq", "lap", "src/lap/transforms.py", "def _unnormalize_quantile(self, x, stats: NormStats):", 1, None),
    ("lap.q99", "lap", "src/lap/datasets/utils/helpers.py", 'BOUNDS_Q99 = "bounds_q99"', 1, None),
    ("lap.cot", "lap", "src/lap/policies/transforms/output_transforms.py", "class CoTOutputs:", 1, None),
    ("lap.wrist_rot_train", "lap", "src/lap/datasets/robot/droid_dataset.py", "NEEDS_WRIST_ROTATION: bool = True", 1, None),
    ("lap.client_chunk", "lap", "scripts/real_robot/shared.py", "CHUNK_STEPS = 8", 1, None),
    ("lap.client_wrist_rot", "lap", "scripts/real_robot/shared.py", "def wrist_camera_rotate_180(self) -> bool:", 1, None),
    ("lap.client_alpha", "lap", "scripts/real_robot/shared.py", "image = np.asarray(image)[..., :3]", 1, None),
    ("lap.client_bgr", "lap", "scripts/real_robot/shared.py", "image = image[..., ::-1]", 1, None),
    ("lap.client_resize", "lap", "scripts/real_robot/shared.py", "return image_tools.resize_with_pad(image, 224, 224)", 1, None),
    ("lap.client_rot6d", "lap", "scripts/real_robot/shared.py", "return np.concatenate([cartesian_position[:3], euler_to_rot6d(euler)])", 1, None),
    ("lap.client_grip_obs", "lap", "scripts/real_robot/shared.py", 'gripper_position = self.process_gripper_observation(np.array([robot_state["gripper_position"]]))', 1, None),
    ("lap.client_grip_fn", "lap", "scripts/real_robot/shared.py", "def process_gripper_observation(", 1, None),
    ("lap.client_req_base", "lap", "scripts/real_robot/shared.py", '"base_0_rgb": curr_obs[self.side_image_name],', 1, None),
    ("lap.client_req_state", "lap", "scripts/real_robot/shared.py", '"state": curr_obs["state"],', 1, None),
    ("lap.client_req_wrist", "lap", "scripts/real_robot/shared.py", 'request["observation"]["left_wrist_0_rgb"] = curr_obs["wrist_image"]', 1, None),
    ("lap.client_prompt", "lap", "scripts/real_robot/shared.py", '"prompt": instruction,', 1, None),
    ("lap.client_droid_grip", "lap", "scripts/real_robot/droid_main.py", "return binarize_gripper_actions_np(invert_gripper_actions_np(gripper_position), threshold=0.5)", 1, None),
    ("lap.client_droid_side", "lap", "scripts/real_robot/droid_main.py", "side_key = self.find_camera_key(image_observations, self.args.left_camera_id, require_left_stream=True)", 1, None),
    ("lap.client_rotate", "lap", "scripts/real_robot/shared.py", "image = image[::-1, ::-1]", 1, None),
    ("lap.droid_cams", "lap", "src/lap/datasets/utils/configs.py", '"primary": "exterior_image_1_left",', 1, None),
    ("lap.ddt_state", "lap", "src/lap/datasets/utils/transforms.py", '[cartesian, binarize_gripper_actions(invert_gripper_actions(gripper), threshold=0.5)], axis=-1', 1, ("def droid_dataset_transform(", 1)),
    ("lap.helpers_rot6d", "lap", "scripts/real_robot/helpers.py", "def euler_to_rot6d(euler_angles: np.ndarray) -> np.ndarray:", 1, None),
    ("lap.helpers_post", "lap", "scripts/real_robot/helpers.py", "class ActionChunkPostProcessor:", 1, None),
    # ---- openvla: openvla@c8f03f4, bridge_data_robot@b841131, interbotix, openvla/openvla-7b@47a0ec7
    ('ovla.std_reg', 'openvla', 'prismatic/vla/datasets/rlds/oxe/transforms.py', '"bridge_orig": bridge_orig_dataset_transform,', 1, None),
    ('ovla.std_def', 'openvla', 'prismatic/vla/datasets/rlds/oxe/transforms.py', 'def bridge_orig_dataset_transform(', 1, None),
    ('ovla.std_first', 'openvla', 'prismatic/vla/datasets/rlds/oxe/transforms.py', 'the first timestep has an all-zero action, so we remove it!', 1, ('def bridge_orig_dataset_transform(', 1)),
    ('ovla.std_grip', 'openvla', 'prismatic/vla/datasets/rlds/oxe/transforms.py', 'binarize_gripper_actions(trajectory["action"][:, -1])[:, None],', 1, ('def bridge_orig_dataset_transform(', 1)),
    ('ovla.std_relabel', 'openvla', 'prismatic/vla/datasets/rlds/oxe/transforms.py', 'trajectory = relabel_bridge_actions(trajectory)', 1, ('def bridge_orig_dataset_transform(', 1)),
    ('ovla.relabel_move', 'openvla', 'prismatic/vla/datasets/rlds/utils/data_utils.py', 'movement_actions = traj["observation"]["state"][1:, :6] - traj["observation"]["state"][:-1, :6]', 1, None),
    ('ovla.relabel_trunc', 'openvla', 'prismatic/vla/datasets/rlds/utils/data_utils.py', 'traj_truncated = tf.nest.map_structure(lambda x: x[:-1], traj)', 1, None),
    ('ovla.relabel_grip', 'openvla', 'prismatic/vla/datasets/rlds/utils/data_utils.py', 'traj_truncated["action"] = tf.concat([movement_actions, traj["action"][:-1, -1:]], axis=1)', 1, None),
    ('ovla.bin_open', 'openvla', 'prismatic/vla/datasets/rlds/utils/data_utils.py', 'open_mask, closed_mask = actions > 0.95, actions < 0.05', 1, None),
    ('ovla.norm_formula', 'openvla', 'prismatic/vla/datasets/rlds/utils/data_utils.py', 'tf.clip_by_value(2 * (x - low) / (high - low + 1e-8) - 1, -1, 1),', 1, None),
    ('ovla.cfg_bridge', 'openvla', 'prismatic/vla/datasets/rlds/oxe/configs.py', '"bridge_orig": {', 1, None),
    ('ovla.cfg_cam', 'openvla', 'prismatic/vla/datasets/rlds/oxe/configs.py', '"image_obs_keys": {"primary": "image_0", "secondary": "image_1", "wrist": None},', 1, ('"bridge_orig": {', 1)),
    ('ovla.cfg_state', 'openvla', 'prismatic/vla/datasets/rlds/oxe/configs.py', '"state_obs_keys": ["EEF_state", None, "gripper_state"],', 1, ('"bridge_orig": {', 1)),
    ('ovla.cfg_enc', 'openvla', 'prismatic/vla/datasets/rlds/oxe/configs.py', '"action_encoding": ActionEncoding.EEF_POS,', 1, ('"bridge_orig": {', 1)),
    ('ovla.norm_mask', 'openvla', 'prismatic/vla/datasets/rlds/oxe/materialize.py', 'dataset_kwargs["action_normalization_mask"] = [True] * 6 + [False]', 1, None),
    ('ovla.norm_q99', 'openvla', 'prismatic/vla/datasets/datasets.py', 'action_proprio_normalization_type=NormalizationType.BOUNDS_Q99,', 1, None),
    ('ovla.window', 'openvla', 'prismatic/vla/datasets/datasets.py', 'window_size=1,', 1, None),
    ('ovla.action_window', 'openvla', 'prismatic/vla/datasets/datasets.py', 'future_action_window_size=0,', 1, None),
    ('ovla.bins', 'openvla', 'prismatic/vla/action_tokenizer.py', 'self.bins = np.linspace(min_action, max_action, self.n_bins)', 1, None),
    ('ovla.generate', 'openvla', 'prismatic/extern/hf/modeling_prismatic.py', 'generated_ids = self.generate(input_ids, max_new_tokens=self.get_action_dim(unnorm_key), **kwargs)', 1, None),
    ('ovla.unnorm', 'openvla', 'prismatic/extern/hf/modeling_prismatic.py', '0.5 * (normalized_actions + 1) * (action_high - action_low) + action_low,', 1, None),
    ('ovla.client_hz', 'openvla', 'experiments/robot/bridge/run_bridgev2_eval.py', 'control_frequency: float = 5', 1, None),
    ('ovla.client_nocrop', 'openvla', 'experiments/robot/bridge/run_bridgev2_eval.py', 'assert not cfg.center_crop, "`center_crop`', 1, None),
    ('ovla.client_key', 'openvla', 'experiments/robot/bridge/run_bridgev2_eval.py', 'cfg.unnorm_key = "bridge_orig"', 1, None),
    ('ovla.client_pre', 'openvla', 'experiments/robot/bridge/run_bridgev2_eval.py', 'obs["full_image"] = get_preprocessed_image(obs, resize_size)', 1, None),
    ('ovla.client_act', 'openvla', 'experiments/robot/bridge/run_bridgev2_eval.py', 'action = get_action(', 1, None),
    ('ovla.client_step', 'openvla', 'experiments/robot/bridge/run_bridgev2_eval.py', 'obs, _, _, _, _ = env.step(action)', 1, None),
    ('ovla.resize224', 'openvla', 'experiments/robot/robot_utils.py', 'resize_size = 224', 1, None),
    ('ovla.jpeg', 'openvla', 'experiments/robot/bridge/bridgev2_utils.py', 'img = tf.image.encode_jpeg(img)', 1, None),
    ('ovla.lanczos', 'openvla', 'experiments/robot/bridge/bridgev2_utils.py', 'img = tf.image.resize(img, resize_size, method="lanczos3", antialias=True)', 1, None),
    ('ovla.prompt', 'openvla', 'experiments/robot/openvla_utils.py', 'prompt = f"In: What action ', 1, None),
    ('ovla.predict', 'openvla', 'experiments/robot/openvla_utils.py', 'action = vla.predict_action(**inputs, unnorm_key=unnorm_key, do_sample=False)', 1, None),
    ('ovla.deploy_host', 'openvla', 'vla-scripts/deploy.py', 'def run(self, host: str = ', 1, None),
    ('ovla.deploy_trust', 'openvla', 'vla-scripts/deploy.py', 'self.processor = AutoProcessor.from_pretrained(self.openvla_path, trust_remote_code=True)', 1, None),
    ('ovla.deploy_fa2', 'openvla', 'vla-scripts/deploy.py', 'attn_implementation: Optional[str] = "flash_attention_2"', 1, None),
    ('ovla.deploy_inputs', 'openvla', 'vla-scripts/deploy.py', 'inputs = self.processor(prompt, Image.fromarray(image).convert("RGB"))', 1, None),
    ('bdr.euler', 'bdr', 'widowx_envs/widowx_envs/utils/transformation_utils.py', 'R = np.dot(R_z, np.dot( R_y, R_x ))', 1, None),
    ('bdr.t2s', 'bdr', 'widowx_envs/widowx_envs/utils/transformation_utils.py', 'euler = rotationMatrixToEulerAngles(rot.dot(default_rotation.transpose()), check_error_thresh=1e-5)', 1, None),
    ('bdr.s2t', 'bdr', 'widowx_envs/widowx_envs/utils/transformation_utils.py', 'trans = RpToTrans(eulerAnglesToRotationMatrix(euler).dot(default_rotation), xyz)', 1, None),
    ('bdr.local_doc', 'bdr', 'widowx_envs/widowx_envs/utils/transformation_utils.py', 'the rotation is around the position of the end-effector (axes are the same as world)', 1, None),
    ('bdr.default_rot', 'bdr', 'widowx_envs/widowx_controller/src/widowx_controller/widowx_controller.py', 'DEFAULT_ROTATION = np.array([[0 , 0, 1.0],', 1, None),
    ('bdr.default_rot_base', 'bdr', 'widowx_envs/widowx_controller/src/widowx_controller/widowx_controller.py', 'self.default_rot = np.dot(tr.eulerAnglesToRotationMatrix([0, 0, normal_base_angle]), DEFAULT_ROTATION)', 1, None),
    ('bdr.fk', 'bdr', 'widowx_envs/widowx_controller/src/widowx_controller/widowx_controller.py', 'pose = FKinSpace(self.bot.arm.robot_des.M, self.bot.arm.robot_des.Slist, joint_positions)', 1, None),
    ('bdr.full_state', 'bdr', 'widowx_envs/widowx_envs/base/robot_base_env.py', 'return tr.transform2state(eep, self._controller.get_gripper_position(), self._controller.default_rot)', 1, None),
    ('bdr.exec_local', 'bdr', 'widowx_envs/widowx_envs/base/robot_base_env.py', 'delta_transform, grasp_action = tr.action2transform_local(action, self._controller.get_cartesian_pose()[:3])', 1, None),
    ('bdr.exec_compose', 'bdr', 'widowx_envs/widowx_envs/base/robot_base_env.py', 'next_transform = delta_transform.dot(prev_transform)', 1, None),
    ('bdr.grip_mid', 'bdr', 'widowx_envs/widowx_envs/base/robot_base_env.py', 'gripper_midpoint = 0.5', 1, None),
    ('bdr.ws_angle', 'bdr', 'widowx_envs/widowx_envs/base/robot_base_env.py', "'workspace_rotation_angle_z': 0,", 1, None),
    ('ibx.ee_gripper', 'ibx_arm', 'interbotix_ros_xsarms/interbotix_xsarm_descriptions/urdf/wx250s.urdf.xacro', '<origin rpy="0 0 0" xyz="0.027575 0 0"/>', 1, None),
    ('ibx.finger_axis', 'ibx_arm', 'interbotix_ros_xsarms/interbotix_xsarm_descriptions/urdf/wx250s.urdf.xacro', '<axis xyz="0 1 0"/>', 1, ('<joint name="left_finger" type="prismatic">', 1)),
    ('ibx.M', 'ibx_tb', 'interbotix_xs_toolbox/interbotix_xs_modules/src/interbotix_xs_modules/mr_descriptions.py', 'M = np.array([[1.0, 0.0, 0.0, 0.458325],', 1, ('class wx250s:', 1)),
    ('ovla.mix_note', 'openvla', 'prismatic/conf/vla.py', 'We adopt two stages, training on a mixture including DROID for 70% of training', 1, None),
    ('ovla.mix_final', 'openvla', 'prismatic/conf/vla.py', 'data_mix: str = "oxe_magic_soup_plus_minus"', 1, None),
    ('ovla.mix_droid', 'openvla', 'prismatic/vla/datasets/rlds/oxe/mixtures.py', '("droid", 0.06),', 1, ('"oxe_magic_soup_plus": [', 1)),
    ('ovla.mix_minus_droid', 'openvla', 'prismatic/vla/datasets/rlds/oxe/mixtures.py', '# ("droid", 0.06),', 1, ('"oxe_magic_soup_plus_minus": [', 1)),
    ('ovck.bridge', 'openvla_ckpt', 'config.json', '"bridge_orig": {', 1, None),
    ('ovck.bins', 'openvla_ckpt', 'config.json', '"n_action_bins": 256,', 1, None),
    ('ovck.resize', 'openvla_ckpt', 'config.json', '"image_resize_strategy": "resize-naive",', 1, None),
    # ---- pi05_droid_jointpos_polaris: openpi@215abfb, DROID@33ae6a6
    ("polaris.cfg", "openpi", "src/openpi/training/misc/polaris_config.py", 'name="pi05_droid_jointpos_polaris",', 1, None),
    ("polaris.h15", "openpi", "src/openpi/training/misc/polaris_config.py", "model=pi0_config.Pi0Config(action_horizon=15, pi05=True),", 1, None),
    ("polaris.asset", "openpi", "src/openpi/training/misc/polaris_config.py", 'asset_id="droid",', 1, ('name="pi05_droid_jointpos_polaris",', 1)),
    ("polaris.mix", "openpi", "src/openpi/training/misc/polaris_config.py", 'name="polaris_droid_cotrain_dataset",', 1, ('name="pi05_droid_jointpos_polaris",', 1)),
    ("polaris.space", "openpi", "src/openpi/training/misc/polaris_config.py", "action_space=droid_rlds_dataset.DroidActionSpace.JOINT_POSITION,", 1, ('name="pi05_droid_jointpos_polaris",', 1)),
    ("polaris.label_jp", "openpi", "src/openpi/training/droid_rlds_dataset.py", 'traj["action_dict"]["joint_position"]', 1, None),
    ("polaris.jp_branch", "openpi", "src/openpi/training/config.py", "if self.action_space == droid_rlds_dataset.DroidActionSpace.JOINT_POSITION:", 1, None),
    ("polaris.mask", "openpi", "src/openpi/training/config.py", "delta_action_mask = _transforms.make_bool_mask(7, -1)", 1, ("if self.action_space == droid_rlds_dataset.DroidActionSpace.JOINT_POSITION:", 1)),
    ("polaris.delta_in", "openpi", "src/openpi/training/config.py", "inputs=[_transforms.DeltaActions(delta_action_mask)],", 1, ("if self.action_space == droid_rlds_dataset.DroidActionSpace.JOINT_POSITION:", 1)),
    ("polaris.abs_out", "openpi", "src/openpi/training/config.py", "outputs=[_transforms.AbsoluteActions(delta_action_mask)],", 1, ("if self.action_space == droid_rlds_dataset.DroidActionSpace.JOINT_POSITION:", 1)),
    ("polaris.abs_add", "openpi", "src/openpi/transforms.py", "actions[..., :dims] += np.expand_dims(np.where(mask, state[..., :dims], 0), axis=-2)", 1, None),
    ("polaris.droid_inputs", "openpi", "src/openpi/training/config.py", "inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],", 1, ("class RLDSDroidDataConfig(DataConfigFactory):", 1)),
]

CITE = re.compile(r"`(" + "|".join(sorted(REPOS, key=len, reverse=True)) + r"):([A-Za-z0-9_./-]+):(\d+)`")


def commit_of(root: pathlib.Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "--short=7", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def local_file(repo: str, path: str) -> pathlib.Path:
    root, _, alias = REPOS[repo]
    return root / alias.get(path, path)


def resolve() -> dict:
    files: dict[tuple[str, str], list[str]] = {}
    out = {"repos": {}, "anchors": {}, "errors": []}
    for repo, (root, pinned, _) in REPOS.items():
        c = commit_of(root) if pinned else None
        out["repos"][repo] = {"root": str(root), "pinned": pinned, "installed": c,
                              "ok": (c == pinned) if pinned else root.exists()}
        if not out["repos"][repo]["ok"]:
            out["errors"].append(f"{repo}: installed {c}, pinned {pinned}, root exists {root.exists()}")
    for key, repo, path, anchor, nth, after in REGISTRY:
        f = local_file(repo, path)
        if (repo, path) not in files:
            files[(repo, path)] = f.read_text().splitlines() if f.exists() else []
        lines = files[(repo, path)]
        start = 0
        if after is not None:
            a_hits = [i for i, s in enumerate(lines) if after[0] in s]
            if len(a_hits) < after[1]:
                out["errors"].append(f"{key}: 'after' anchor not found in {repo}:{path}")
                continue
            start = a_hits[after[1] - 1] + 1
        hits = [i for i in range(start, len(lines)) if anchor in lines[i]]
        if len(hits) < nth:
            out["errors"].append(f"{key}: anchor not found ({nth}) in {repo}:{path}")
            continue
        i = hits[nth - 1]
        out["anchors"][key] = {"cite": f"{repo}:{path}:{i + 1}", "repo": repo, "path": path, "line": i + 1,
                               "text": lines[i].strip()}
    return out


def check_labels(res: dict, text: str | None = None) -> dict:
    text = LABELS_MD.read_text() if text is None else text
    known = {(a["repo"], a["path"], a["line"]) for a in res["anchors"].values()}
    cites = [(m.group(1), m.group(2), int(m.group(3))) for m in CITE.finditer(text)]
    bad = sorted({f"{r}:{p}:{n}" for r, p, n in cites if (r, p, n) not in known})
    return {"citations": len(cites), "unique": len(set(cites)), "unverified": bad}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="check the citations in docs/LABELS.md")
    args = ap.parse_args()
    res = resolve()
    for key, a in res["anchors"].items():
        print(f"{key:26s} `{a['cite']}`  {a['text'][:90]}")
    if args.check:
        res["labels_md"] = check_labels(res)
        print(json.dumps(res["labels_md"], indent=1))
    p = DATA_ROOT / "eval/labels/labels_citations.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1))
    print("errors:", res["errors"])
    if res["errors"] or (args.check and res["labels_md"]["unverified"]):
        sys.exit(1)


if __name__ == "__main__":
    main()
