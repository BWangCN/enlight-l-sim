"""The Franka + Robotiq "ghost" of the swapped images: a drawing without physics.

Built from the same URDF and with SAPIEN's own URDF parser as the physical DROID robot of condition A
(franka_robotiq.py), so that its meshes and materials are the same: one kinematic actor per link that has visuals,
without collision shapes, excluded from the simulator state. Its link poses come from the parsed joint records
(SAPIEN's convention: child = parent . pose_in_parent . joint motion about x . pose_in_child^-1), so they equal the
articulation's link poses for the same joint values (datagen/tests/test_armswap.py).

Configuration: the pad centre at the Grav's grasp centre (grav_tcp), the opening equal to the Grav's
measured pad gap (clipped to the Robotiq's 0.4-86 mm), the base at the virtual Franka's base, the arm configuration
the Franka IK solution closest to a given joint state (the bridge's virtual Franka): damped-least-squares IK of the
flange pose T_F_link8 = T_F_E . T_E_tcp . T_gc_tcp^-1 . T_link8_pad(gap)^-1, seeded with that state.
"""

from __future__ import annotations

import numpy as np
import sapien

from datagen.armswap import robotiq
from datagen.armswap.franka_robotiq import ARM_JOINTS, GRIPPER_JOINTS, URDF_PATH

IK_POS_TOL = 1e-3  # m (swap_views.py, check a)
IK_ROT_TOL = np.deg2rad(0.5)


def _M(p: sapien.Pose) -> np.ndarray:
    return p.to_transformation_matrix()


def _rx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    T = np.eye(4)
    T[1:3, 1:3] = [[c, -s], [s, c]]
    return T


class Ghost:
    def __init__(self, scene, base_world: np.ndarray, name: str = "ghost"):
        loader = scene.create_urdf_loader()
        parsed = loader.parse(URDF_PATH)
        ab = parsed["articulation_builders"][0]
        self.links = []  # (name, parent index, joint name, type, P_parent, P_child_inv)
        index = {}
        pending = list(ab.link_builders)
        while pending:  # parents first
            for lb in list(pending):
                if lb.parent is None or lb.parent in index.values() or lb.parent.name in index:
                    jr = lb.joint_record
                    parent = None if lb.parent is None else index[lb.parent.name]
                    self.links.append((lb.name, parent, jr.name, jr.joint_type, _M(jr.pose_in_parent), np.linalg.inv(_M(jr.pose_in_child)), lb))
                    index[lb.name] = len(self.links) - 1
                    pending.remove(lb)
        self.base = np.eye(4)
        self.base[:3, 3] = base_world
        self.actors = {}
        for i, (lname, *_rest, lb) in enumerate(self.links):
            if not lb.visual_records:
                continue
            b = scene.create_actor_builder()
            b.visual_records = list(lb.visual_records)
            b.initial_pose = sapien.Pose(p=[0.0, 0.0, -5.0])
            self.actors[lname] = b.build_kinematic(name=f"{name}_{lname}")
        self._render_bodies = [a._objs[0].find_component_by_type(sapien.render.RenderBodyComponent) for a in self.actors.values()]
        self.visible = True
        self.hide()
        self.q = None

    # ------------------------------------------------------------------ kinematics
    def link_poses(self, q_arm: np.ndarray, gap: float) -> dict[str, np.ndarray]:
        th = float(robotiq.theta_from_gap(gap))
        vals = {n: float(v) for n, v in zip(ARM_JOINTS, q_arm)}
        vals.update({n: robotiq.LINKAGE[n] * th for n in GRIPPER_JOINTS})
        out, frames = {}, []
        for lname, parent, jname, jtype, Pp, Pci, _lb in self.links:
            T = self.base if parent is None else frames[parent]
            if parent is not None:
                if jtype in ("revolute", "revolute_unwrapped", "continuous"):
                    T = T @ Pp @ _rx(vals.get(jname, 0.0)) @ Pci
                elif jtype == "fixed":
                    T = T @ Pp @ Pci
                else:
                    raise ValueError(jtype)
            frames.append(T)
            out[lname] = T
        return out

    def set_configuration(self, q_arm: np.ndarray, gap: float) -> None:
        poses = self.link_poses(q_arm, gap)
        for lname, actor in self.actors.items():
            actor.set_pose(sapien.Pose(poses[lname]))
        self.q = (np.asarray(q_arm, dtype=float).copy(), float(gap))

    def pad_centre(self, q_arm: np.ndarray, gap: float) -> np.ndarray:
        """World pose of the pad centre: position = midpoint of the two pad boxes' centres, axes = the gripper base's."""
        P = self.link_poses(q_arm, gap)
        mid = 0.5 * (P["left_inner_finger_pad"][:3, 3] + P["right_inner_finger_pad"][:3, 3])
        T = P["robotiq_arg2f_base_link"].copy()
        T[:3, 3] = mid
        return T

    # ------------------------------------------------------------------ visibility
    def show(self) -> None:
        if not self.visible:
            for rb in self._render_bodies:
                rb.enable()
            self.visible = True

    def hide(self) -> None:
        if self.visible:
            for rb in self._render_bodies:
                rb.disable()
            self.visible = False


def ghost_ik(chain_flange, T_F_link8: np.ndarray, q_seed: np.ndarray) -> tuple[np.ndarray, bool, float, float]:
    """Franka IK of the flange pose (Franka frame), seeded with the virtual Franka's state (closest solution)."""
    q, ok, pe, re = chain_flange.ik(T_F_link8[None], np.asarray(q_seed, dtype=float)[None], max_iters=200,
                                    pos_tol=1e-5, rot_tol=1e-4)
    good = bool(pe[0] <= IK_POS_TOL and re[0] <= IK_ROT_TOL)
    return q[0], good, float(pe[0]), float(re[0])


def flange_target(T_F_tcp: np.ndarray, gap: float, T_gc_tcp: np.ndarray) -> np.ndarray:
    """Flange pose that puts the Robotiq's pad centre (at pad gap `gap`) on the canonical TCP pose T_F_tcp."""
    T_l8_pad = np.eye(4)
    T_l8_pad[2, 3] = float(robotiq.centre_from_flange(np.clip(gap, robotiq.GAP_CLOSED, robotiq.GAP_OPEN)))
    return T_F_tcp @ np.linalg.inv(T_gc_tcp) @ np.linalg.inv(T_l8_pad)
