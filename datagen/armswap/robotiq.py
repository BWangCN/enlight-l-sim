"""Robotiq 2F-85 (ManiSkill asset robotiq_2f_85.urdf) on the Franka flange: pad gap, pad centre and knuckle angle.

Geometry from the URDF (robotiq_arg2f_base_link frame; z = approach axis, the fingers close along y):
  - right outer knuckle joint at (0, +0.0306011, 0.054904), axis x; the left one is rotated by pi about z;
  - knuckle -> inner finger joint: (0, 0.0315, -0.0041) + (0, 0.0061, 0.0471) = (0, 0.0376, 0.0430) in the knuckle
    frame; the inner finger joint turns by -theta (parallelogram), so the pad keeps the base's orientation;
  - pad box (0.022 x 0.00635 x 0.0375 m) centre at (0, -0.0220203, 0.03242) from the inner finger joint.
For knuckle angle theta (0 open .. 0.81 closed), each pad centre is at
    y = 0.0306011 - 0.0220203 + 0.0376 cos(theta) - 0.0430 sin(theta),   z = 0.054904 + 0.03242 + 0.0376 sin + 0.0430 cos
(mirrored in y for the left pad); pad gap = 2 (y - 0.00635 / 2). The coupling puts the base 13.9 mm beyond the flange
(make_franka_robotiq.py). datagen/tests/test_armswap.py checks these relations against SAPIEN's forward kinematics.
"""

from __future__ import annotations

import numpy as np

KNUCKLE_Y, KNUCKLE_Z = 0.0306011, 0.054904
BAR_Y, BAR_Z = 0.0376, 0.0430
PAD_DY, PAD_DZ = -0.0220203, 0.03242
PAD_HALF_T = 0.00635 / 2
COUPLING = 0.0070 + 0.0069  # flange -> robotiq_arg2f_base_link along the flange axis (m)
THETA_MAX = 0.81  # URDF limit of the outer knuckle joints
LINKAGE = {"left_outer_knuckle_joint": 1.0, "right_outer_knuckle_joint": 1.0, "left_inner_knuckle_joint": 1.0,
           "right_inner_knuckle_joint": 1.0, "left_inner_finger_joint": -1.0, "right_inner_finger_joint": -1.0}


def pad_y(theta):
    return KNUCKLE_Y + PAD_DY + BAR_Y * np.cos(theta) - BAR_Z * np.sin(theta)


def gap_from_theta(theta):
    """Pad gap (m) between the two pad faces."""
    return 2.0 * (pad_y(theta) - PAD_HALF_T)


def theta_from_gap(gap):
    """Knuckle angle for a pad gap (m), clipped to [0, THETA_MAX] (gaps 0.4 .. 86.0 mm)."""
    y = np.asarray(gap, dtype=float) / 2.0 + PAD_HALF_T - KNUCKLE_Y - PAD_DY  # = BAR_Y cos - BAR_Z sin = r cos(t + a)
    r, a = np.hypot(BAR_Y, BAR_Z), np.arctan2(BAR_Z, BAR_Y)
    t = np.arccos(np.clip(y / r, -1.0, 1.0)) - a
    return np.clip(t, 0.0, THETA_MAX)


def centre_z_base(theta):
    """Pad centre along the approach axis from robotiq_arg2f_base_link (m)."""
    return KNUCKLE_Z + PAD_DZ + BAR_Y * np.sin(theta) + BAR_Z * np.cos(theta)


def centre_from_flange(gap):
    """Distance (m) from the flange (panda_link8) to the pad centre, along the flange axis, at pad gap `gap`."""
    return COUPLING + centre_z_base(theta_from_gap(gap))


GAP_OPEN = float(gap_from_theta(0.0))  # 0.0860 m
GAP_CLOSED = float(gap_from_theta(THETA_MAX))


def joint_qpos(gap, names) -> np.ndarray:
    """Values of the six linkage joints (in the order of `names`) for a pad gap."""
    th = float(theta_from_gap(gap))
    return np.array([LINKAGE[n] * th for n in names])
