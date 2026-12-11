"""Flexiv Grav gripper: the exact relation between the linkage angle and the pad gap.

Geometry from flexiv_description@4345ffd urdf/common/grav_macro.xacro (all in the grav_base_link frame):
  - left/right outer knuckle joints at y = -/+0.0325 m, z = 0.0825 m, axis x; the right one is rotated by pi
    about z, so both fingers move symmetrically in the y-z plane (the fingers open along flange y);
  - bar length 0.058 m (inner finger joint at z = 0.058 in the outer bar frame); the inner finger joint
    mimics the knuckle with factor -1, so the finger mount stays parallel to the base (parallelogram);
  - finger tip origin at (0, 0.010, 0.0235) in the finger mount frame;
  - the pad is the face of the finger tip collision mesh (meshes/Grav/collision/finger_tip.stl, visual
    rpy (0, 0, pi/2), scale 1e-3) with the largest y in the tip frame: y = PAD_FACE_Y (measured by
    datagen/tests/test_grav.py from the mesh), length 35.7 mm along the tool axis, width 13.3 mm.
For knuckle angle theta, each pad face is at |y| = 0.0325 - 0.010 + 0.058 sin(theta) - PAD_FACE_Y, so

    gap(theta) = 2 * (0.0225 - PAD_FACE_Y) + 0.116 * sin(theta)          [m]

The upstream mimic (theta = 9.404 * width - 0.155) is linear in the width; it matches this relation only at
the ends (4.1 mm too wide at 60 mm). Widths in this repository are always pad gaps and are
converted with the exact relation in both directions.
"""

from __future__ import annotations

import numpy as np
import torch

KNUCKLE_Y = 0.0325
TIP_Y = 0.010
BAR_LENGTH = 0.058
PAD_FACE_Y = 0.013460  # m, in the finger tip frame (checked against the mesh by datagen/tests/test_grav.py)
THETA_LOWER, THETA_UPPER = -0.155, 0.7854  # URDF limits of left_outer_knuckle_joint
GAP_OFFSET = 2.0 * (KNUCKLE_Y - TIP_Y - PAD_FACE_Y)  # 0.01808 m
GAP_GAIN = 2.0 * BAR_LENGTH  # 0.116 m
WIDTH_MIN, WIDTH_MAX = 0.0, 0.100  # command range (m), the bridge's gripper range
WIDTH_SPEED = 0.2  # m/s, finger_width_joint velocity limit in the URDF

# Linkage joints driven by the width controller, with the factor applied to theta (grav_macro.xacro mimics).
LINKAGE_MULTIPLIER = {
    "left_outer_knuckle_joint": 1.0,
    "right_outer_knuckle_joint": 1.0,
    "left_inner_knuckle_joint": 1.0,
    "right_inner_knuckle_joint": 1.0,
    "left_inner_finger_joint": -1.0,
    "right_inner_finger_joint": -1.0,
}


def gap_from_theta(theta):
    if torch.is_tensor(theta):
        return GAP_OFFSET + GAP_GAIN * torch.sin(theta)
    return GAP_OFFSET + GAP_GAIN * np.sin(theta)


def theta_from_gap(gap):
    """Knuckle angle for a pad gap (m), clipped to the joint limits (reachable gaps: 0.17 .. 100.10 mm)."""
    if torch.is_tensor(gap):
        s = torch.clamp((gap - GAP_OFFSET) / GAP_GAIN, -1.0, 1.0)
        return torch.clamp(torch.asin(s), THETA_LOWER, THETA_UPPER)
    s = np.clip((np.asarray(gap, dtype=float) - GAP_OFFSET) / GAP_GAIN, -1.0, 1.0)
    return np.clip(np.arcsin(s), THETA_LOWER, THETA_UPPER)


def upstream_linear_theta(width):
    """The upstream URDF mimic, for comparison only: theta = 9.404 * width - 0.155."""
    return 9.404 * np.asarray(width, dtype=float) - 0.155


def pad_tip_z(theta):
    """Tool-axis coordinate (m, grav_base_link frame) of the finger tip frame: 0.0825 + 0.058 cos + 0.0235."""
    return 0.0825 + BAR_LENGTH * np.cos(theta) + 0.0235
