"""Rigid-transform helpers shared by the bridge.

Conventions used everywhere in bridge/ (canonical interface):
  * pose7 = [x, y, z, qw, qx, qy, qz]  (metres, unit quaternion, scalar first)
  * homogeneous transforms are 4x4 float64 arrays, ``T_a_b`` maps coordinates in frame b to frame a
  * Euler angles "xyz" are scipy's *extrinsic* xyz (R = Rz(yaw) @ Ry(pitch) @ Rx(roll)), which is the
    convention of DROID's ``cartesian_position`` (droid/misc/transformations.py uses
    ``R.from_euler("xyz", ...)``).

scipy uses scalar-last quaternions; the helpers below convert explicitly.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R


def quat_wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    return np.concatenate([q[..., 1:4], q[..., 0:1]], axis=-1)


def quat_xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    return np.concatenate([q[..., 3:4], q[..., 0:3]], axis=-1)


def rot_from_wxyz(q: np.ndarray) -> R:
    return R.from_quat(quat_wxyz_to_xyzw(q))


def canonical_quat(q_wxyz: np.ndarray) -> np.ndarray:
    """Normalise and pick the hemisphere with qw >= 0 (q and -q are the same rotation)."""
    q = np.asarray(q_wxyz, dtype=float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(q[..., :1] < 0, -q, q)


def pose7_to_matrix(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    T = np.zeros(p.shape[:-1] + (4, 4))
    T[..., :3, :3] = rot_from_wxyz(p[..., 3:7].reshape(-1, 4)).as_matrix().reshape(p.shape[:-1] + (3, 3))
    T[..., :3, 3] = p[..., :3]
    T[..., 3, 3] = 1.0
    return T


def matrix_to_pose7(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=float)
    q = R.from_matrix(T[..., :3, :3].reshape(-1, 3, 3)).as_quat().reshape(T.shape[:-2] + (4,))
    return np.concatenate([T[..., :3, 3], canonical_quat(quat_xyzw_to_wxyz(q))], axis=-1)


def euler6_to_matrix(p6: np.ndarray) -> np.ndarray:
    """[x, y, z, roll, pitch, yaw] (extrinsic xyz, DROID convention) -> 4x4."""
    p6 = np.asarray(p6, dtype=float)
    T = np.zeros(p6.shape[:-1] + (4, 4))
    T[..., :3, :3] = R.from_euler("xyz", p6[..., 3:6].reshape(-1, 3)).as_matrix().reshape(p6.shape[:-1] + (3, 3))
    T[..., :3, 3] = p6[..., :3]
    T[..., 3, 3] = 1.0
    return T


def matrix_to_euler6(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=float)
    e = R.from_matrix(T[..., :3, :3].reshape(-1, 3, 3)).as_euler("xyz").reshape(T.shape[:-2] + (3,))
    return np.concatenate([T[..., :3, 3], e], axis=-1)


def make_T(rotation: np.ndarray | None = None, translation: np.ndarray | None = None) -> np.ndarray:
    T = np.eye(4)
    if rotation is not None:
        T[:3, :3] = rotation
    if translation is not None:
        T[:3, 3] = translation
    return T


def rpy_xyz_to_matrix(rpy, xyz) -> np.ndarray:
    """URDF origin (fixed-axis roll-pitch-yaw, i.e. extrinsic xyz) -> 4x4."""
    return make_T(R.from_euler("xyz", rpy).as_matrix(), xyz)


def inv_T(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=float)
    Ti = np.zeros_like(T)
    Rt = np.swapaxes(T[..., :3, :3], -1, -2)
    Ti[..., :3, :3] = Rt
    Ti[..., :3, 3] = -np.einsum("...ij,...j->...i", Rt, T[..., :3, 3])
    Ti[..., 3, 3] = 1.0
    return Ti


def rotation_angle_between(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    """Geodesic angle (rad) between rotation matrices (batched)."""
    Rrel = np.einsum("...ji,...jk->...ik", Ra, Rb)
    c = (np.trace(Rrel, axis1=-2, axis2=-1) - 1.0) / 2.0
    return np.arccos(np.clip(c, -1.0, 1.0))


def rotvec_error(R_target: np.ndarray, R_current: np.ndarray) -> np.ndarray:
    """Rotation vector (base frame) taking R_current to R_target: log(R_target R_current^T)."""
    Rerr = np.einsum("...ij,...kj->...ik", R_target, R_current)
    flat = Rerr.reshape(-1, 3, 3)
    return R.from_matrix(flat).as_rotvec().reshape(Rerr.shape[:-2] + (3,))
