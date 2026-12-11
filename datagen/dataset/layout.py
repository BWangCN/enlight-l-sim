"""Column layout of the per-episode dataset rows (observation.state and action), built from a render cache
(datagen/dataset/render_cache.py). numpy only.

Frames t = 0 .. T-1 of an episode of T control steps (the final state T has no action; it appears only as the
reached state of frame T-1):
  observation.state[t] = the robot's state at step t (after t commands), i.e. what the policy sees when it
                         computes command t;
  action[t]            = what was commanded at step t (logged at roll-out time), and the robot's state reached
                         at step t+1 (= observation.state[t+1]).
Poses: tool frame grav_tcp in the Enlight base frame, metres; quaternion [qw, qx, qy, qz] with qw >= 0 (the
bridge's canonical_quat, RobotInterface convention); 9d = [x, y, z] + the first two ROWS of the rotation
matrix (a 6-D rotation representation), continuous where the quaternion's sign is not.
"""

from __future__ import annotations

import numpy as np

POSE7 = ["x", "y", "z", "qw", "qx", "qy", "qz"]
POSE9 = ["x", "y", "z", "r00", "r01", "r02", "r10", "r11", "r12"]
JOINTS = [f"joint{i}" for i in range(1, 8)]

# (key, names, unit, description)
STATE_FIELDS = [
    ("tcp_pose", POSE7, "m, unit quaternion", "measured tool pose (grav_tcp) in the base frame"),
    ("tcp_9d", POSE9, "m, rotation-matrix rows", "the same pose as xyz + rot6d"),
    ("gripper_gap", ["gap"], "m", "measured pad gap"),
    ("joint_position", JOINTS, "rad", "measured arm joint positions"),
    ("joint_velocity", JOINTS, "rad/s", "measured arm joint velocities"),
]
ACTION_FIELDS = [
    ("cmd_tcp_pose", POSE7, "m, unit quaternion", "forward kinematics of the commanded joint target"),
    ("cmd_tcp_9d", POSE9, "m, rotation-matrix rows", "the commanded pose as xyz + rot6d"),
    ("cmd_joint_target", JOINTS, "rad", "commanded arm joint target (PD set-point)"),
    ("cmd_gripper_gap", ["gap"], "m", "commanded pad gap"),
    ("reached_tcp_pose", POSE7, "m, unit quaternion", "tool pose reached at t+1"),
    ("reached_tcp_9d", POSE9, "m, rotation-matrix rows", "the reached pose as xyz + rot6d"),
    ("reached_joint_position", JOINTS, "rad", "arm joint positions reached at t+1"),
    ("reached_gripper_gap", ["gap"], "m", "pad gap reached at t+1"),
]


def slices(fields) -> dict[str, tuple[int, int]]:
    out, i = {}, 0
    for key, names, _, _ in fields:
        out[key] = (i, i + len(names))
        i += len(names)
    return out


STATE_SLICES = slices(STATE_FIELDS)
ACTION_SLICES = slices(ACTION_FIELDS)
STATE_DIM = sum(len(f[1]) for f in STATE_FIELDS)  # 31
ACTION_DIM = sum(len(f[1]) for f in ACTION_FIELDS)  # 48
STATE_NAMES = [f"{k}.{n}" for k, names, _, _ in STATE_FIELDS for n in names]
ACTION_NAMES = [f"{k}.{n}" for k, names, _, _ in ACTION_FIELDS for n in names]


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], axis=-1)
    return R.reshape(q.shape[:-1] + (3, 3))


def canonical(p7: np.ndarray) -> np.ndarray:
    """qw >= 0 (bridge canonical_quat)."""
    p = np.array(p7, dtype=np.float64)
    p[..., 3:] *= np.where(p[..., 3:4] < 0, -1.0, 1.0)
    return p


def pose9(p7: np.ndarray) -> np.ndarray:
    R = quat_wxyz_to_matrix(p7[..., 3:])
    return np.concatenate([p7[..., :3], R[..., :2, :].reshape(R.shape[:-2] + (6,))], axis=-1)


def state_all(c: dict) -> np.ndarray:
    """observation.state rows of all T+1 recorded states (T+1, 31), float64, from a render cache c."""
    tcp = canonical(c["tcp_pose"])
    return np.concatenate([tcp, pose9(tcp), c["gripper_gap"][:, None], c["joint_position"], c["joint_velocity"]], axis=1)


def build_rows(c: dict) -> tuple[np.ndarray, np.ndarray]:
    """observation.state (T, 31) and action (T, 48), float32, from a render cache c (render_cache.py)."""
    T = len(c["cmd_joint_target"])
    tcp = canonical(c["tcp_pose"])  # (T+1, 7)
    state_all_ = state_all(c)  # (T+1, 31)
    cmd = canonical(c["cmd_tcp_pose"])
    action = np.concatenate([
        cmd, pose9(cmd), c["cmd_joint_target"], c["cmd_gripper_gap"][:, None],
        tcp[1:], pose9(tcp[1:]), c["joint_position"][1:], c["gripper_gap"][1:, None],
    ], axis=1)
    assert state_all_.shape == (T + 1, STATE_DIM) and action.shape == (T, ACTION_DIM)
    return state_all_[:T].astype(np.float32), action.astype(np.float32)
