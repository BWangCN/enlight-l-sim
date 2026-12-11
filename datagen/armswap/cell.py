"""The arm-swap cell (profile table_pad): frames, start poses, cameras.

World frame = ManiSkill's (table top z = 0). The virtual Franka's base ("Franka frame") stands on the table top at
franka_base_world (ManiSkill's usual Panda position); the Enlight base is at franka_base_world + T_F_E (0.175, 0, 0.015)
m on a pad (datagen/configs/armswap_cell.yaml; C.use_cell("table_pad") selects this cell for the whole process). Both
bases have the world's orientation, so a position in the Franka frame is world - franka_base_world.

Start pose of every episode, both robots: the grasp centre (the Grav's grav_tcp; the Robotiq's pad centre at the
table_pad grasp-centre offset) at START_TCP_F in the Franka frame, pointing down, the closing axis along -y (the
orientation of DROID's home pose, whose grasp centre is at (0.36, 0, 0.33): too close to the Enlight's base for its
safety envelope, datagen/armswap/reach_maps.py). Joint configurations: the Franka's is the IK solution closest to DROID's
home configuration, the Enlight's the IK solution from a planar seed (J1 = J3 = J5 = 0); no random joint noise.
Grippers start open (Grav 0.085 m, the bridge's open width; Robotiq fully open, 0.086 m).

Cameras (datagen/configs/armswap_cell.yaml), both 320 x 180 with the nominal intrinsics of DROID's ZED Mini cameras
(102 deg horizontal field of view, principal point at the centre):
  exterior  exterior camera 1 of the medoid droid_100 calibration, fixed in the Franka frame;
  wrist     DROID's wrist camera geometry (median of 26 DROID calibrations) relative to panda_link8 on the Franka; on the
            Enlight the same pose relative to the grasp centre, fixed to grav_tcp
            (T_tcp_cam = inv(T_link8_gc T_gc_tcp) T_link8_cam).
"""

from __future__ import annotations

import functools

import numpy as np
import sapien
import yaml

from datagen import config as C

START_TCP_F = np.array([0.46, 0.0, 0.26])
CV_TO_SAPIEN = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])  # R_sapien = R_cv @ CV_TO_SAPIEN


@functools.lru_cache(None)
def cell_cfg() -> dict:
    return yaml.safe_load((C.REPO / "datagen/configs/armswap_cell.yaml").read_text())


@functools.lru_cache(None)
def alignment():
    from bridge.adapters.alignment import Alignment

    return Alignment.load(profile=cell_cfg()["alignment_profile"])


def franka_base_world() -> np.ndarray:
    return np.asarray(cell_cfg()["franka_base_world"], dtype=float)


def enlight_base_world() -> np.ndarray:
    return franka_base_world() + alignment().T_F_E[:3, 3]


def down_pose(p, yaw: float) -> np.ndarray:
    """Tool pointing down, closing axis (y) at `yaw` in the horizontal plane; 4x4."""
    y = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    T = np.eye(4)
    T[:3, :3] = np.stack([np.cross(y, z), y, z], 1)
    T[:3, 3] = p
    return T


def start_tcp_F() -> np.ndarray:
    return down_pose(START_TCP_F, -np.pi / 2)


@functools.lru_cache(None)
def start_q_franka() -> np.ndarray:
    from bridge.adapters.franka import panda_tool_chain

    from datagen.armswap.franka_robotiq import DROID_HOME_Q

    ch = panda_tool_chain(alignment().T_link8_gc)
    q, ok, pe, re = ch.ik(start_tcp_F()[None], DROID_HOME_Q[None], max_iters=500, pos_tol=1e-6, rot_tol=1e-6)
    assert ok[0], (pe, re)
    return q[0]


@functools.lru_cache(None)
def start_q_enlight() -> np.ndarray:
    from bridge.core.twin import enlight_chain

    ch = enlight_chain(True)
    T = np.linalg.inv(alignment().T_F_E) @ start_tcp_F() @ alignment().T_gc_tcp
    seed = np.array([0.0, 0.2, 0.0, 1.3, 0.0, -1.6, -np.pi])
    q, ok, pe, re = ch.ik(T[None], seed[None], max_iters=500, pos_tol=1e-6, rot_tol=1e-6)
    assert ok[0], (pe, re)
    return q[0]


def intrinsic() -> np.ndarray:
    k = cell_cfg()["cameras"]["intrinsics"]
    return np.array([[k["fx"], 0.0, k["cx"]], [0.0, k["fy"], k["cy"]], [0.0, 0.0, 1.0]])


def image_wh() -> tuple[int, int]:
    k = cell_cfg()["cameras"]["intrinsics"]
    return int(k["width"]), int(k["height"])


def cv_to_sapien_pose(T_cv: np.ndarray) -> sapien.Pose:
    T = np.array(T_cv, dtype=float)
    R = T[:3, :3] @ CV_TO_SAPIEN
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = T[:3, 3]
    return sapien.Pose(M)


def exterior_cam_world_cv() -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = franka_base_world()
    return T @ np.asarray(cell_cfg()["cameras"]["exterior"]["T_franka_cam_cv"], dtype=float)


def wrist_cam_link8_cv() -> np.ndarray:
    return np.asarray(cell_cfg()["cameras"]["wrist"]["T_link8_cam_cv"], dtype=float)


def wrist_cam_tcp_cv() -> np.ndarray:
    """The wrist camera relative to the canonical TCP (grav_tcp), same camera-to-grasp-centre geometry as on DROID."""
    al = alignment()
    return np.linalg.inv(al.T_link8_gc @ al.T_gc_tcp) @ wrist_cam_link8_cv()
