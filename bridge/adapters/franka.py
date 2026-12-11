"""Virtual Franka Panda kinematics and the DROID control conventions it is driven with.

Sources (DROID at commit 33ae6a6, see THIRD_PARTY.md):
  * Joint origins: DROID's MuJoCo model droid/robot_ik/franka/panda.xml (identical to franka_description
    panda_arm.urdf): link1 at z=0.333, link3 at y=-0.316, link4/5 x=+-0.0825, link5 y=0.384,
    link7 x=0.088, link8 (flange) z=0.107 from link7, hand rotated -pi/4 about z from link8.
  * Joint limits: DROID config/panda/franka_panda.yaml (polymetis robot model used by DROID).
  * ee frame of DROID ``cartesian_position``: polymetis ``robot_model.forward_kinematics`` with
    ``ee_link_name: panda_link8`` (DROID config/panda/franka_panda.yaml, droid/franka/robot.py
    get_robot_state), Euler "xyz" extrinsic via scipy (droid/misc/transformations.py).
  * joint_velocity -> joint delta: droid/robot_ik/robot_ik_solver.py ``joint_velocity_to_delta``.
"""

from __future__ import annotations

import numpy as np

from bridge.core.kinematics import SerialChain, chain_from_origins
from bridge.core.transforms import make_T
from scipy.spatial.transform import Rotation as R

PI2 = np.pi / 2

# DROID config/panda/franka_panda.yaml (joint_limits_low / joint_limits_high)
PANDA_Q_LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
PANDA_Q_UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
# Franka Panda datasheet joint velocity limits (rad/s), used only for reporting
PANDA_QD_MAX = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])

_PANDA_SPEC = [
    ("panda_joint1", "revolute", (0, 0, 0.333), (0, 0, 0), (0, 0, 1)),
    ("panda_joint2", "revolute", (0, 0, 0), (-PI2, 0, 0), (0, 0, 1)),
    ("panda_joint3", "revolute", (0, -0.316, 0), (PI2, 0, 0), (0, 0, 1)),
    ("panda_joint4", "revolute", (0.0825, 0, 0), (PI2, 0, 0), (0, 0, 1)),
    ("panda_joint5", "revolute", (-0.0825, 0.384, 0), (-PI2, 0, 0), (0, 0, 1)),
    ("panda_joint6", "revolute", (0, 0, 0), (PI2, 0, 0), (0, 0, 1)),
    ("panda_joint7", "revolute", (0.088, 0, 0), (PI2, 0, 0), (0, 0, 1)),
    ("panda_joint8", "fixed", (0, 0, 0.107), (0, 0, 0), (0, 0, 1)),
]


def panda_flange_chain() -> SerialChain:
    """Chain panda_link0 -> panda_link8 (the flange; DROID's ``cartesian_position`` frame)."""
    spec = []
    k = 0
    for name, jt, xyz, rpy, ax in _PANDA_SPEC:
        if jt == "fixed":
            spec.append((name, jt, xyz, rpy, ax, -np.inf, np.inf, np.inf))
        else:
            spec.append((name, jt, xyz, rpy, ax, PANDA_Q_LOWER[k], PANDA_Q_UPPER[k], PANDA_QD_MAX[k]))
            k += 1
    return chain_from_origins(spec, "panda_link0->panda_link8")


def panda_tool_chain(T_flange_tool: np.ndarray) -> SerialChain:
    return panda_flange_chain().with_tip(T_flange_tool, name="panda_link0->tool")


# ----------------------------------------------------------------------------- DROID control law
DROID_CONTROL_HZ = 15.0
DROID_MAX_JOINT_DELTA = 0.2  # rad per control step, RobotIKSolver.relative_max_joint_delta (all joints)


def droid_joint_velocity_to_delta(joint_velocity: np.ndarray) -> np.ndarray:
    """Reimplements DROID ``RobotIKSolver.joint_velocity_to_delta`` (droid/robot_ik/robot_ik_solver.py), batched over
    leading dims, with the same results.

    relative_max_joint_vel = joint_delta_to_velocity(relative_max_joint_delta) = 0.2/0.2 = 1 for every
    joint; if max_i |v_i| > 1 the whole vector is scaled down by that maximum; delta = v * 0.2 rad.
    """
    v = np.asarray(joint_velocity, dtype=float)
    norm = np.abs(v).max(axis=-1, keepdims=True)  # / relative_max_joint_vel (== 1)
    v = np.where(norm > 1.0, v / np.maximum(norm, 1e-12), v)
    return v * DROID_MAX_JOINT_DELTA


def droid_client_postprocess_joint_action(action8: np.ndarray) -> np.ndarray:
    """openpi examples/droid/main.py: binarise the gripper at 0.5, then clip every dim to [-1, 1]."""
    a = np.array(action8, dtype=float)
    a[..., -1] = (a[..., -1] > 0.5).astype(float)
    return np.clip(a, -1.0, 1.0)


# ----------------------------------------------------------------------------- DROID euler helpers
def droid_euler_to_matrix(euler_xyz: np.ndarray) -> np.ndarray:
    e = np.asarray(euler_xyz, dtype=float)
    return R.from_euler("xyz", e.reshape(-1, 3)).as_matrix().reshape(e.shape[:-1] + (3, 3))


def droid_cartesian_to_T(cart6: np.ndarray) -> np.ndarray:
    c = np.asarray(cart6, dtype=float)
    T = np.zeros(c.shape[:-1] + (4, 4))
    T[..., :3, :3] = droid_euler_to_matrix(c[..., 3:6])
    T[..., :3, 3] = c[..., :3]
    T[..., 3, 3] = 1
    return T


def T_hand_from_flange() -> np.ndarray:
    """panda_link8 -> panda_hand: rotation -pi/4 about z (panda.xml / franka_description)."""
    return make_T(R.from_euler("z", -np.pi / 4).as_matrix(), np.zeros(3))
