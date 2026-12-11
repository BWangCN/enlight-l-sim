"""LAP-3B wrapper: builds requests exactly like lap@3958d14 scripts/real_robot/droid_main.py
(DroidEvalRunner, non-upstream mode ``run()``) with shared.py and helpers.py.

Reference client, step by step:
  * cameras: side image = LEFT stereo image of the camera with ``left_camera_id`` (DroidEvalRunner
    resolves the side key from left_camera_id), wrist = LEFT image of the wrist camera;
  * colour: ``image[..., :3]`` then ``[..., ::-1]`` (ZED BGRA -> RGB; DROID RLDS frames are already RGB);
  * rotation: side image not rotated, wrist image rotated by 180 deg (``wrist_camera_rotate_180`` = True;
    LAP training rotates DROID wrist images by 180 deg too: DroidDataset.NEEDS_WRIST_ROTATION);
  * resize: ``openpi_client.image_tools.resize_with_pad(image, 224, 224)``;
  * state: cartesian_position = [x, y, z, rot6d(euler)] (9), rot6d = first two columns of
    R.from_euler("xyz", euler); gripper_position = binarize(1 - g, threshold 0.5) (1 = open);
    state = concat(cartesian_position, gripper_position) (10); also joint_position (7) and the raw euler (3);
  * request: {"observation": {"base_0_rgb", "cartesian_position", "gripper_position", "joint_position",
    "state", "euler", "left_wrist_0_rgb"}, "prompt": instruction};
  * response: "actions" (16, 7) from the flow action expert, converted to absolute Cartesian targets by
    bridge.adapters.delta_eef.response_to_droid_targets (first 8 executed).
"""

from __future__ import annotations

import numpy as np
from openpi_client import image_tools
from scipy.spatial.transform import Rotation as R

from bridge.adapters.delta_eef import CHUNK_STEPS, response_to_droid_targets
from bridge.policies.common import DroidObs

NAME = "lap_3b"
EXPECTED_CHUNK = (16, 7)


def euler_to_rot6d(euler: np.ndarray) -> np.ndarray:
    m = R.from_euler("xyz", euler, degrees=False).as_matrix()
    return np.concatenate([m[:, 0], m[:, 1]], axis=0)


def binarize_gripper_actions_np(actions: np.ndarray, threshold: float = 0.95) -> np.ndarray:
    """helpers.binarize_gripper_actions_np (backward propagation of the last decisive value)."""
    actions = actions.astype(np.float32)
    n = actions.shape[0]
    new = np.zeros_like(actions)
    open_mask = actions > threshold
    closed_mask = actions < (1 - threshold)
    in_between = ~(open_mask | closed_mask)
    carry = actions[-1] > threshold
    for i in reversed(range(n)):
        if not in_between[i]:
            carry = open_mask[i]
        new[i] = float(carry)
    return new


def lap_gripper_obs(gripper_position: float) -> np.ndarray:
    return binarize_gripper_actions_np(1.0 - np.array([gripper_position]), threshold=0.5)


def build_request(obs: DroidObs, use_wrist_camera: bool = True) -> dict:
    side = image_tools.resize_with_pad(np.asarray(obs.exterior_rgb)[..., :3], 224, 224)
    wrist = np.asarray(obs.wrist_rgb)[..., :3][::-1, ::-1]
    wrist = image_tools.resize_with_pad(np.ascontiguousarray(wrist), 224, 224)
    cart = np.asarray(obs.cartesian_position, dtype=np.float64)
    euler = cart[3:6].copy()
    cartesian_position = np.concatenate([cart[:3], euler_to_rot6d(euler)])
    grip = lap_gripper_obs(obs.gripper_position)
    req = {
        "observation": {
            "base_0_rgb": side,
            "cartesian_position": cartesian_position,
            "gripper_position": np.asarray(grip),
            "joint_position": np.asarray(obs.joint_position, dtype=np.float64),
            "state": np.concatenate([cartesian_position, grip]),
            "euler": euler,
        },
        "prompt": obs.prompt,
    }
    if use_wrist_camera:
        req["observation"]["left_wrist_0_rgb"] = wrist
    return req


def native_chunk(response: dict, obs: DroidObs) -> dict:
    raw = np.asarray(response["actions"], dtype=np.float64)
    if raw.shape != EXPECTED_CHUNK:
        raise ValueError(f"unexpected LAP chunk shape {raw.shape}, expected {EXPECTED_CHUNK}")
    cart = np.asarray(obs.cartesian_position, dtype=np.float64)
    targets = response_to_droid_targets(response, cart[:3], cart[3:6], float(lap_gripper_obs(obs.gripper_position)[0]),
                                        chunk_steps=CHUNK_STEPS)
    return {"raw": raw, "targets": targets}  # (8, 7): xyz, euler xyz, gripper {0,1} (1 = closed)
