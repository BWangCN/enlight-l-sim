"""pi05_droid wrapper: builds requests exactly like openpi examples/droid/main.py (openpi@215abfb).

Reference client, step by step:
  * cameras: the chosen external camera's LEFT stereo image -> "observation/exterior_image_1_left",
    the wrist camera's LEFT image -> "observation/wrist_image_left" (only left stereo images were trained on);
  * colour: ZED frames are BGRA -> drop alpha -> BGR->RGB (DROID RLDS frames are already RGB);
  * no rotation of any image (openpi's DROID training pipeline does not rotate the wrist image);
  * resize: ``openpi_client.image_tools.resize_with_pad(img, 224, 224)`` on the client;
  * state: "observation/joint_position" = robot_state["joint_positions"] (7, rad),
           "observation/gripper_position" = [robot_state["gripper_position"]] (1, DROID normalised 0 open .. 1 closed);
  * prompt: the free-form instruction, unchanged;
  * response: "actions" (15, 8) for pi05_droid (action_horizon=15; main.py's assert of (10, 8) is for
    pi0-FAST): 7 joint velocities + 1 gripper position; executed open-loop for open_loop_horizon=8 steps,
    each step: gripper binarised at 0.5, all dims clipped to [-1, 1], then
    RobotEnv(action_space="joint_velocity", gripper_action_space="position").step(action).
"""

from __future__ import annotations

import numpy as np
from openpi_client import image_tools

from bridge.adapters.franka import droid_client_postprocess_joint_action
from bridge.policies.common import DroidObs

NAME = "pi05_droid"
OPEN_LOOP_HORIZON = 8
EXPECTED_CHUNK = (15, 8)


def build_request(obs: DroidObs) -> dict:
    return {
        "observation/exterior_image_1_left": image_tools.resize_with_pad(obs.exterior_rgb, 224, 224),
        "observation/wrist_image_left": image_tools.resize_with_pad(obs.wrist_rgb, 224, 224),
        "observation/joint_position": np.asarray(obs.joint_position, dtype=np.float64),
        "observation/gripper_position": np.array([obs.gripper_position], dtype=np.float64),
        "prompt": obs.prompt,
    }


def native_chunk(response: dict, horizon: int = OPEN_LOOP_HORIZON) -> dict:
    """Model-native actions for the steps that the reference client executes."""
    raw = np.asarray(response["actions"], dtype=np.float64)
    if raw.shape != EXPECTED_CHUNK:
        raise ValueError(f"unexpected pi05_droid chunk shape {raw.shape}, expected {EXPECTED_CHUNK}")
    executed = droid_client_postprocess_joint_action(raw[:horizon])
    return {
        "raw": raw,
        "joint_velocity": executed[:, :7],  # clipped to [-1, 1] as executed
        "gripper": executed[:, 7],  # binarised {0, 1}, DROID convention (1 = closed)
    }
