"""pi05_droid_jointpos_polaris wrapper: request construction and response conversion for openpi's joint-position
pi0.5 of the PolaRiS configs. Label card: docs/LABELS.md.

Installed code (openpi@215abfb):
  * config `pi05_droid_jointpos_polaris` (src/openpi/training/misc/polaris_config.py:30-52): Pi0Config(action_horizon=15,
    pi05=True); RLDSDroidDataConfig with action_space=DroidActionSpace.JOINT_POSITION; norm stats asset_id "droid" from
    the checkpoint's assets (checkpoint gs://openpi-assets/checkpoints/polaris/pi05_droid_jointpos_polaris).
  * labels (src/openpi/training/droid_rlds_dataset.py:118-126, 173-191): concat(action_dict/joint_position,
    action_dict/gripper_position) at t .. t+14, the last action repeated past the episode's end.
  * transforms (src/openpi/training/config.py:398-409): DroidInputs (the same request keys and state as pi05_droid),
    then for JOINT_POSITION DeltaActions(make_bool_mask(7, -1)) on the way in (joint targets relative to the state's
    joint_position, the gripper absolute) and AbsoluteActions with the same mask on the way out. The server therefore
    returns ABSOLUTE joint targets: actions (15, 8) = [7 joint positions (rad), gripper position (0 open .. 1 closed)].
    Quantile normalisation (config.py:187; transforms.py:141-145 and 175-181), without clipping.
  * request: identical to pi05_droid's (policies/droid_policy.py DroidInputs; examples/droid/main.py builds it).
Reference client: openpi@215abfb has none for this config. Its examples/droid/main.py drives joint VELOCITIES and clips
every dimension to [-1, 1] (main.py:149), which destroys absolute joint targets. Execution here follows DROID's
RobotEnv(action_space="joint_position", gripper_action_space="position"): each chunk element is the Franka's desired joint position for one 15 Hz step,
joint targets not clipped; the gripper binarised at 0.5 as main.py does (main.py:141); open-loop horizon 8 (main.py's,
and the arm-swap runner's REPLAN_EVERY).
"""

from __future__ import annotations

import json
import pathlib

import numpy as np

from bridge.policies import pi05_droid
from bridge.policies.common import DroidObs

NAME = "pi05_droid_jointpos_polaris"
CONFIG = "pi05_droid_jointpos_polaris"
CHECKPOINT = "gs://openpi-assets/checkpoints/polaris/pi05_droid_jointpos_polaris"
CHECKPOINT_SUBDIR = "openpi-assets/checkpoints/polaris/pi05_droid_jointpos_polaris"  # under $OPENPI_DATA_HOME
OPEN_LOOP_HORIZON = 8
EXPECTED_CHUNK = (15, 8)
DELTA_MASK = (True,) * 7 + (False,)  # make_bool_mask(7, -1)


def build_request(obs: DroidObs) -> dict:
    """The same request as pi05_droid's: both models use openpi's DroidInputs."""
    return pi05_droid.build_request(obs)


def native_chunk(response: dict, horizon: int = OPEN_LOOP_HORIZON) -> dict:
    """Model-native actions for the steps a DROID joint-position client executes: absolute joint targets (not
    clipped) and the gripper binarised at 0.5 (1 = closed)."""
    raw = np.asarray(response["actions"], dtype=np.float64)
    if raw.shape != EXPECTED_CHUNK:
        raise ValueError(f"unexpected {NAME} chunk shape {raw.shape}, expected {EXPECTED_CHUNK}")
    ex = raw[:horizon].copy()
    ex[:, 7] = (ex[:, 7] > 0.5).astype(float)
    return {"raw": raw, "joint_position": ex[:, :7], "gripper": ex[:, 7]}


def load_norm_stats(checkpoint_dir: str | pathlib.Path) -> dict:
    d = json.loads((pathlib.Path(checkpoint_dir) / "assets/droid/norm_stats.json").read_text())["norm_stats"]
    return {k: {kk: np.asarray(vv, dtype=np.float64) for kk, vv in v.items()} for k, v in d.items()}


def server_view_of_labels(label: np.ndarray, state8: np.ndarray, norm: dict) -> np.ndarray:
    """What the server returns when the model reproduces its training label exactly (the oracle round trip).

    label: (15, 8) absolute [joint_position, gripper_position] commands at t .. t+14; state8: [joint_position,
    gripper_position] observed at t. Path of the installed code: DeltaActions (label - state on the masked dims),
    quantile Normalize, the model's float32 output, Unnormalize, and AbsoluteActions with the state as the server
    holds it (normalised, float32, un-normalised)."""
    lab = np.asarray(label, dtype=np.float64)
    st = np.asarray(state8, dtype=np.float64)
    mask = np.asarray(DELTA_MASK)
    a_q01, a_q99 = norm["actions"]["q01"][:8], norm["actions"]["q99"][:8]
    s_q01, s_q99 = norm["state"]["q01"][:8], norm["state"]["q99"][:8]
    delta = lab - np.where(mask, st, 0.0)[None]
    a_n = ((delta - a_q01) / (a_q99 - a_q01 + 1e-6) * 2.0 - 1.0).astype(np.float32)
    s_n = ((st - s_q01) / (s_q99 - s_q01 + 1e-6) * 2.0 - 1.0).astype(np.float32)
    a_u = (a_n.astype(np.float64) + 1.0) / 2.0 * (a_q99 - a_q01 + 1e-6) + a_q01
    s_u = (s_n.astype(np.float64) + 1.0) / 2.0 * (s_q99 - s_q01 + 1e-6) + s_q01
    return a_u + np.where(mask, s_u, 0.0)[None]
