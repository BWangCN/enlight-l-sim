"""openvla wrapper: request construction and response conversion for openvla/openvla-7b.

Reference client: openvla@c8f03f4 experiments/robot/bridge/run_bridgev2_eval.py, with bridgev2_utils.py
(get_preprocessed_image, resize_image), robot_utils.py (get_image_resize_size, get_action) and openvla_utils.py
(get_vla_action). Server: vla-scripts/deploy.py (OpenVLAServer, POST /act), started through
bridge/policies/servers/loopback_openvla.py. Checkpoint openvla/openvla-7b @ 47a0ec7fc4ec123775a391911046cf33cf9ed83f.
Label card: docs/LABELS.md.

Request (line numbers at c8f03f4):
  * image: the camera image obs["full_image"] (RGB uint8, any size) -> resize_image(img, (224, 224))
    (bridgev2_utils.py:101-115): JPEG encode and decode with TensorFlow, tf.image.resize "lanczos3" with antialias,
    round, clip, uint8. center_crop must be off for Bridge (run_bridgev2_eval.py:84); 224 from
    robot_utils.get_image_resize_size (48-60).
  * prompt: ``PROMPT`` below, the template of openvla_utils.py:163 filled with task_label.lower() (the deploy
    server builds the same string from "instruction", deploy.py:58-62).
  * unnorm_key "bridge_orig" (run_bridgev2_eval.py:87).
Response: one 7-D action per call, [dx, dy, dz, droll, dpitch, dyaw, gripper], decoded from 7 tokens of 256 bins and
un-normalised with the bridge_orig statistics (modeling_prismatic.py:506-536). The reference client queries once per
step at control_frequency 5 Hz and executes that action (run_bridgev2_eval.py:71, 126-160).

Bridge's frames (bridge_data_robot@b841131, which openvla's widowx_env.py talks to; documented in docs/LABELS.md):
  * state = [x, y, z, roll, pitch, yaw, gripper] (robot_base_env.py:276-278 get_full_state = transform2state):
    position of the interbotix wx250s ee_gripper_link in the WidowX base frame (x forward, z up), and Euler angles of
    R_ee @ default_rot^T (transformation_utils.py:128-134) with E(roll, pitch, yaw) = Rz(yaw) @ Ry(pitch) @ Rx(roll)
    (eulerAnglesToRotationMatrix, 73-91: extrinsic x-y-z). default_rot = DEFAULT_ROTATION
    (widowx_controller.py:44-46, 203; workspace_rotation_angle_z = 0 by default): the tool's x axis points down at
    zero angles. So R_ee = E(euler) @ DEFAULT_ROTATION (state2transform, 136-140).
  * label (openvla's, docs/LABELS.md): state[t+1, :6] - state[t, :6] component-wise, gripper binarised (1 = open).

Conversion (this repository's, from the label definition): the target the response stands for is
  p* = p[t] + a[0:3],  euler* = euler[t] + a[3:6] (component-wise),  R* = E(euler*) @ DEFAULT_ROTATION,
which reproduces state[t+1] exactly for an oracle label. The WidowX controller itself executes the six numbers
differently (robot_base_env.py:181-185, transformation_utils.py:142-160): a rotation E(a[3:6]) in world axes about
the tool point, applied to the previous TARGET pose. Both agree to first order; bridge/scripts/openvla_bridge_eval.py
measures the difference.
Canonical TCP: tcp = ee_gripper_link with axes z_tcp = x_ee (approach), y_tcp = y_ee (finger travel), x_tcp = -z_ee
(R_EE_TCP), shifted along the approach axis by tip_alignment.tcp_offset_along_approach_m; the WidowX base is placed
in the Enlight base by T_E_W (base_alignment). Both values are in bridge/configs/openvla_bridge.yaml.
"""

from __future__ import annotations

import math
import pathlib

import numpy as np
import yaml

NAME = "openvla"
RESIZE = (224, 224)
UNNORM_KEY = "bridge_orig"
CONTROL_HZ = 5
PROMPT = "In: What action should the robot take to {}?\nOut:"
# bridge_data_robot widowx_controller.py:44-46 (and openvla widowx_env.py:21 state_to_eep)
DEFAULT_ROTATION = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
# canonical TCP axes (columns) in WidowX ee_gripper_link axes: x_tcp = -z_ee, y_tcp = y_ee, z_tcp = x_ee
R_EE_TCP = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
CONFIG = pathlib.Path(__file__).resolve().parents[1] / "configs" / "openvla_bridge.yaml"


# ----------------------------------------------------------------------------- request
def resize_image(img: np.ndarray, resize_size: tuple[int, int] = RESIZE) -> np.ndarray:
    """Copy of openvla@c8f03f4 experiments/robot/bridge/bridgev2_utils.py:101-115 resize_image (TensorFlow ops;
    the upstream module cannot be imported without bridge_data_robot's widowx_envs package).

    openvla: MIT License, Copyright (c) 2024 Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti
    (https://github.com/openvla/openvla/blob/c8f03f48af692657d3060c19588038c7220e9af9/LICENSE)."""
    import tensorflow as tf

    assert isinstance(resize_size, tuple)
    img = tf.image.encode_jpeg(img)  # Encode as JPEG, as done in RLDS dataset builder
    img = tf.io.decode_image(img, expand_animations=False, dtype=tf.uint8)  # Immediately decode back
    img = tf.image.resize(img, resize_size, method="lanczos3", antialias=True)
    img = tf.cast(tf.clip_by_value(tf.round(img), 0, 255), tf.uint8)
    return img.numpy()


def build_prompt(task_label: str) -> str:
    return PROMPT.format(task_label.lower())


def build_request(full_image: np.ndarray, task_label: str) -> dict:
    """Payload for deploy.py's POST /act: the preprocessed image, the instruction (the server builds the prompt)."""
    assert full_image.dtype == np.uint8 and full_image.ndim == 3 and full_image.shape[2] == 3
    return {"image": resize_image(full_image), "instruction": task_label, "unnorm_key": UNNORM_KEY}


def query(payload: dict, port: int, host: str = "127.0.0.1", timeout: float = 60.0) -> np.ndarray:
    """deploy.py's documented client (requests + json_numpy, its docstring lines 13-24), loopback by default."""
    import json_numpy
    import requests

    json_numpy.patch()
    r = requests.post(f"http://{host}:{port}/act", json=payload, timeout=timeout)
    r.raise_for_status()
    out = r.json()
    if isinstance(out, str):
        raise RuntimeError(f"server returned {out!r}")
    return np.asarray(out, dtype=np.float64)


# ----------------------------------------------------------------------------- Bridge frames
def euler_to_matrix(euler: np.ndarray) -> np.ndarray:
    """(..., 3) -> (..., 3, 3): Rz(yaw) @ Ry(pitch) @ Rx(roll), as eulerAnglesToRotationMatrix (vectorised)."""
    e = np.asarray(euler, dtype=np.float64)
    cx, sx, cy, sy, cz, sz = np.cos(e[..., 0]), np.sin(e[..., 0]), np.cos(e[..., 1]), np.sin(e[..., 1]), \
        np.cos(e[..., 2]), np.sin(e[..., 2])
    R = np.empty(e.shape[:-1] + (3, 3))
    R[..., 0, 0] = cz * cy
    R[..., 0, 1] = cz * sy * sx - sz * cx
    R[..., 0, 2] = cz * sy * cx + sz * sx
    R[..., 1, 0] = sz * cy
    R[..., 1, 1] = sz * sy * sx + cz * cx
    R[..., 1, 2] = sz * sy * cx - cz * sx
    R[..., 2, 0] = -sy
    R[..., 2, 1] = cy * sx
    R[..., 2, 2] = cy * cx
    return R


def matrix_to_euler(R: np.ndarray) -> np.ndarray:
    """Inverse of euler_to_matrix as rotationMatrixToEulerAngles (transformation_utils.py:105-122), one matrix."""
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    if sy >= 1e-6:
        return np.array([math.atan2(R[2, 1], R[2, 2]), math.atan2(-R[2, 0], sy), math.atan2(R[1, 0], R[0, 0])])
    return np.array([math.atan2(-R[1, 2], R[1, 1]), math.atan2(-R[2, 0], sy), 0.0])


def ee_pose(state: np.ndarray, default_rot: np.ndarray = DEFAULT_ROTATION) -> np.ndarray:
    """(..., >=6) Bridge state -> (..., 4, 4) pose of ee_gripper_link in the WidowX base (state2transform)."""
    s = np.asarray(state, dtype=np.float64)
    T = np.zeros(s.shape[:-1] + (4, 4))
    T[..., :3, :3] = euler_to_matrix(s[..., 3:6]) @ default_rot
    T[..., :3, 3] = s[..., :3]
    T[..., 3, 3] = 1.0
    return T


def target_state(state_t: np.ndarray, action: np.ndarray) -> np.ndarray:
    """The response as an absolute Bridge state (label definition): component-wise sums, gripper as returned."""
    s, a = np.asarray(state_t, dtype=np.float64), np.asarray(action, dtype=np.float64)
    out = np.concatenate([s[..., :6] + a[..., :6], a[..., 6:7]], axis=-1)
    return out


def executor_pose(prev_target: np.ndarray, action: np.ndarray, ee_position: np.ndarray) -> np.ndarray:
    """What the WidowX controller does with the action (robot_base_env.py _next_qpos with
    action2transform_local): T = Teef @ [E(a[3:6]), a[0:3]] @ Teef^-1, new target = T @ prev_target (4 x 4 poses)."""
    a = np.asarray(action, dtype=np.float64)
    Teef = np.eye(4)
    Teef[:3, 3] = ee_position
    D = np.eye(4)
    D[:3, :3] = euler_to_matrix(a[3:6])
    D[:3, 3] = a[:3]
    return Teef @ D @ np.linalg.inv(Teef) @ prev_target


# ----------------------------------------------------------------------------- canonical
def load_config(path: pathlib.Path = CONFIG) -> dict:
    return yaml.safe_load(path.read_text())


def T_E_W(cfg: dict | None = None) -> np.ndarray:
    """Pose of the WidowX base in the Enlight base (4 x 4), from the config."""
    cfg = cfg or load_config()
    b = cfg["base_alignment"]
    T = np.eye(4)
    T[:3, :3] = euler_to_matrix(np.array(b["rpy_rad"])[None])[0]
    T[:3, 3] = b["xyz_m"]
    return T


def T_EE_TCP(cfg: dict | None = None) -> np.ndarray:
    cfg = cfg or load_config()
    T = np.eye(4)
    T[:3, :3] = R_EE_TCP
    T[:3, 3] = R_EE_TCP @ np.array([0.0, 0.0, cfg["tip_alignment"]["tcp_offset_along_approach_m"]])
    return T


def canonical_target(state_t: np.ndarray, action: np.ndarray, cfg: dict | None = None) -> tuple[np.ndarray, float]:
    """Response at state_t -> (4 x 4 canonical TCP target in the Enlight base, gripper width in metres)."""
    cfg = cfg or load_config()
    s = target_state(state_t, action)
    T = T_E_W(cfg) @ ee_pose(s) @ T_EE_TCP(cfg)
    g = cfg["gripper"]
    width = g["open_width_m"] if float(s[6]) >= g["open_threshold"] else g["closed_width_m"]
    return T, float(width)


def state_from_tcp(T_tcp: np.ndarray, cfg: dict | None = None) -> np.ndarray:
    """(4 x 4) canonical TCP pose in a base frame whose axes are taken as the WidowX base's -> the Bridge state
    [x, y, z, roll, pitch, yaw] of the corresponding ee_gripper_link (inverse of ee_pose(s) @ T_EE_TCP)."""
    T_ee = np.asarray(T_tcp, dtype=np.float64) @ np.linalg.inv(T_EE_TCP(cfg))
    return np.concatenate([T_ee[:3, 3], matrix_to_euler(T_ee[:3, :3] @ DEFAULT_ROTATION.T)])


def tcp_after_action(T_tcp: np.ndarray, action: np.ndarray, cfg: dict | None = None) -> np.ndarray:
    """The canonical TCP pose a response stands for, from the observed TCP pose T_tcp at the request, in the same
    base frame (its axes taken as the WidowX base's): the label definition applied to the state of T_tcp."""
    s = state_from_tcp(T_tcp, cfg)
    return ee_pose(target_state(np.concatenate([s, [0.0]]), action)[:6]) @ T_EE_TCP(cfg)
