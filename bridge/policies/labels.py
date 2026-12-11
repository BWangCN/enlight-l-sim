"""Training-label definitions of each model, rebuilt from recorded DROID data (oracle chunks).

An oracle chunk is the ground-truth action chunk, built with the model's OWN training-label definition and
expressed at the point that corresponds to what the policy server returns after its output transforms. It
involves no model. The oracle round trip passes it through the response-to-canonical conversion and compares
the result with the recorded signal at the steps after t.

lap_3b (lap@3958d14, verified against the installed code by bridge/scripts/lap_label_parity.py):
  * ``datasets/utils/transforms.py::droid_dataset_transform``:
    - per-step ``action`` = [observation/cartesian_position (cast to float32), gripper];
    - gripper = clip(binarize_gripper_actions(invert_gripper_actions(action_dict/gripper_position), 0.5), 0, 1),
      i.e. the COMMANDED gripper, inverted (1 = open);
    - positions and orientations are the OBSERVED end-effector pose.
  * ``datasets/base_dataset.py::chunk_actions`` (action encoding EEF_POS, not joint):
    - window of H+1 steps t..t+H with last-value padding (indices clamped to T-1);
    - chunk element k = 1..H is
        position: p[t+k] - p[t] (cumulative, not per step),
        rotation: euler_xyz(R_t^T R_{t+k}) (``rotation_utils.euler_diff``; body frame),
        gripper:  window[k-1], i.e. the inverted, binarised command at t+k-1.
  * Training normalisation (``dataset_mixer`` -> ``transforms.NormalizeActionAndProprio``, BOUNDS_Q99):
    scale to [-1, 1] with the global q01/q99 and CLIP. The server's Unnormalize maps it back without a clip.
    So what the server can return is the label clipped to [q01, q99]: ``lap_server_view``.
  * Server output transforms (flow policy): Unnormalize, then ``CoTOutputs`` (identity on "actions"). The
    response is (16, 7) in the label space above.

pi05_droid (openpi@215abfb ``training/droid_rlds_dataset.py`` restructure + chunk_actions, JOINT_VELOCITY):
  * chunk element k = 0..H-1 = [action_dict/joint_velocity[t+k], action_dict/gripper_position[t+k]], with
    last-value padding.
  * Normalisation (quantile, no clip in openpi ``transforms.Normalize``) is undone by Unnormalize.
    ``DroidOutputs`` keeps the first 8 dims.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

LAP_HORIZON = 16
PI05_HORIZON = 15


def lap_binarize_gripper(actions: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """LAP ``binarize_gripper_actions`` (same algorithm as helpers.binarize_gripper_actions_np).

    Values above the threshold are 1 (open), values below are 0. A value exactly at the threshold takes
    the value of the first decisive entry after it; the scan runs backwards from the end."""
    a = np.asarray(actions, dtype=np.float64)
    open_mask, closed_mask = a > threshold, a < (1 - threshold)
    out = np.zeros_like(a)
    carry = float(a[-1] > threshold)
    for i in range(len(a) - 1, -1, -1):
        if open_mask[i] or closed_mask[i]:
            carry = float(open_mask[i])
        out[i] = carry
    return out


def lap_step_actions(cart: np.ndarray, act_gripper: np.ndarray, float32: bool = False) -> np.ndarray:
    """``droid_dataset_transform`` action: (T, 7) = [observed cartesian (6), inverted binarised command]."""
    c = np.asarray(cart, dtype=np.float32 if float32 else np.float64)
    g = np.clip(lap_binarize_gripper(1.0 - np.asarray(act_gripper, dtype=np.float64), 0.5), 0, 1)
    return np.concatenate([c.astype(np.float64), g[:, None]], axis=1)


def lap_label_chunks(cart: np.ndarray, act_gripper: np.ndarray, horizon: int = LAP_HORIZON,
                     float32: bool = False) -> np.ndarray:
    """All training-label chunks of one episode: (T, horizon, 7), LAP ``chunk_actions`` for EEF_POS."""
    act = lap_step_actions(cart, act_gripper, float32)
    T = len(act)
    idx = np.minimum(np.arange(T)[:, None] + np.arange(horizon + 1)[None], T - 1)  # last-value padding
    win = act[idx]  # (T, H+1, 7)
    pos = win[:, 1:, :3] - win[:, :1, :3]
    R0 = R.from_euler("xyz", np.repeat(win[:, 0, 3:6], horizon, axis=0))
    Rk = R.from_euler("xyz", win[:, 1:, 3:6].reshape(-1, 3))
    rot = (R0.inv() * Rk).as_euler("xyz").reshape(T, horizon, 3)  # euler_diff(angles_k, angles_0)
    grip = win[:, :-1, 6:7]
    return np.concatenate([pos, rot, grip], axis=-1)


def lap_server_view(chunks: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The label as the trained model can return it.

    Training normalises with clip, using NormalizeActionAndProprio (eps 1e-8). The server applies
    Unnormalize, ``_unnormalize_quantile`` (eps 1e-6), without a clip.

    Returns (server_view, clipped_mask)."""
    q01, q99 = np.asarray(q01)[: chunks.shape[-1]], np.asarray(q99)[: chunks.shape[-1]]
    scaled = 2.0 * (chunks - q01) / (q99 - q01 + 1e-8) - 1.0
    clipped = (scaled < -1.0) | (scaled > 1.0)
    scaled = np.where(np.equal(q01, q99), 0.0, np.clip(scaled, -1.0, 1.0))
    return (scaled + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01, clipped


def pi05_label_chunks(act_joint_velocity: np.ndarray, act_gripper: np.ndarray, horizon: int = PI05_HORIZON) -> np.ndarray:
    """All pi05_droid training-label chunks of one episode: (T, horizon, 8) with last-value padding."""
    act = np.concatenate([np.asarray(act_joint_velocity, dtype=np.float64),
                          np.asarray(act_gripper, dtype=np.float64)[:, None]], axis=1)
    T = len(act)
    idx = np.minimum(np.arange(T)[:, None] + np.arange(horizon)[None], T - 1)
    return act[idx]
