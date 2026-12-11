"""Serial-chain kinematics (batched numpy): URDF parsing, forward kinematics, Jacobian and a
damped-least-squares IK that respects joint limits.

Used for the Enlight L (KinematicTwin, generated URDF) and for the virtual Franka Panda
(adapters/franka.py), so both robots go through the same, tested code path.
"""

from __future__ import annotations

import dataclasses
import pathlib
import xml.etree.ElementTree as ET

import numpy as np

from bridge.core.transforms import rotvec_error, rpy_xyz_to_matrix


@dataclasses.dataclass(frozen=True)
class ChainJoint:
    name: str
    type: str  # "revolute" | "continuous" | "prismatic" | "fixed"
    origin: np.ndarray  # 4x4 parent->joint frame
    axis: np.ndarray  # (3,) in joint frame
    lower: float = -np.inf
    upper: float = np.inf
    velocity: float = np.inf


class SerialChain:
    """A serial chain root -> tip. Only the movable joints are counted in q."""

    def __init__(self, joints: list[ChainJoint], tip_offset: np.ndarray | None = None, name: str = "chain"):
        self.name = name
        self.joints = joints
        self.movable = [j for j in joints if j.type != "fixed"]
        self.dof = len(self.movable)
        self.lower = np.array([j.lower for j in self.movable])
        self.upper = np.array([j.upper for j in self.movable])
        self.vel_limit = np.array([j.velocity for j in self.movable])
        self.tip_offset = np.eye(4) if tip_offset is None else np.asarray(tip_offset, dtype=float)

    def with_tip(self, tip_offset: np.ndarray, name: str | None = None) -> SerialChain:
        return SerialChain(self.joints, self.tip_offset @ tip_offset, name or self.name)

    # ------------------------------------------------------------------ FK
    def _joint_motion(self, joint: ChainJoint, qi: np.ndarray) -> np.ndarray:
        n = qi.shape[0]
        T = np.tile(np.eye(4), (n, 1, 1))
        if joint.type in ("revolute", "continuous"):
            k = joint.axis / np.linalg.norm(joint.axis)
            K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            s, c = np.sin(qi)[:, None, None], np.cos(qi)[:, None, None]
            T[:, :3, :3] = np.eye(3) + s * K + (1 - c) * (K @ K)
        elif joint.type == "prismatic":
            T[:, :3, 3] = qi[:, None] * joint.axis[None]
        return T

    def fk_all(self, q: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        """Returns tip transforms (N,4,4) and the world frame of every movable joint (list of (N,4,4))."""
        q = np.atleast_2d(np.asarray(q, dtype=float))
        n = q.shape[0]
        T = np.tile(np.eye(4), (n, 1, 1))
        frames = []
        k = 0
        for j in self.joints:
            T = T @ j.origin
            if j.type != "fixed":
                frames.append(T.copy())
                T = T @ self._joint_motion(j, q[:, k])
                k += 1
        return T @ self.tip_offset, frames

    def fk(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=float)
        T, _ = self.fk_all(q.reshape(-1, self.dof))
        return T.reshape(q.shape[:-1] + (4, 4))

    def jacobian(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Geometric Jacobian in the base frame, rows [v; w]. Returns (J (N,6,dof), T_tip (N,4,4))."""
        q = np.atleast_2d(np.asarray(q, dtype=float))
        T_tip, frames = self.fk_all(q)
        p_tip = T_tip[:, :3, 3]
        J = np.zeros((q.shape[0], 6, self.dof))
        for i, (j, F) in enumerate(zip(self.movable, frames)):
            z = F[:, :3, :3] @ (j.axis / np.linalg.norm(j.axis))
            if j.type == "prismatic":
                J[:, :3, i] = z
            else:
                J[:, :3, i] = np.cross(z, p_tip - F[:, :3, 3])
                J[:, 3:, i] = z
        return J, T_tip

    # ------------------------------------------------------------------ IK
    def ik(
        self,
        T_target: np.ndarray,
        q_seed: np.ndarray,
        *,
        max_iters: int = 100,
        pos_tol: float = 1e-4,
        rot_tol: float = 1e-3,
        damping: float = 1e-2,
        rot_weight: float = 0.3,
        step_limit: float = 0.3,
        limit_margin: float = 0.0,
        nullspace_target: np.ndarray | None = None,
        nullspace_gain: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Batched damped-least-squares IK with joint-limit clamping.

        Args:
            T_target: (N,4,4) targets in the chain base frame.
            q_seed: (N,dof) seeds.
            rot_weight: metres per radian used to weight the orientation error.
            limit_margin: keep this far (rad) inside [lower, upper].
        Returns:
            q (N,dof), success (N,), position error (N,) [m], rotation error (N,) [rad]
        """
        T_target = np.asarray(T_target, dtype=float).reshape(-1, 4, 4)
        q = np.array(q_seed, dtype=float).reshape(-1, self.dof).copy()
        lo, hi = self.lower + limit_margin, self.upper - limit_margin
        q = np.clip(q, lo, hi)
        W = np.diag([1, 1, 1, rot_weight, rot_weight, rot_weight])
        active = np.ones(q.shape[0], dtype=bool)
        pos_err = np.full(q.shape[0], np.inf)
        rot_err = np.full(q.shape[0], np.inf)
        for _ in range(max_iters):
            idx = np.nonzero(active)[0]
            if idx.size == 0:
                break
            J, T = self.jacobian(q[idx])
            ep = T_target[idx, :3, 3] - T[:, :3, 3]
            er = rotvec_error(T_target[idx, :3, :3], T[:, :3, :3])
            pe, re = np.linalg.norm(ep, axis=1), np.linalg.norm(er, axis=1)
            pos_err[idx], rot_err[idx] = pe, re
            done = (pe < pos_tol) & (re < rot_tol)
            active[idx[done]] = False
            idx, J, ep, er = idx[~done], J[~done], ep[~done], er[~done]
            if idx.size == 0:
                break
            e = np.concatenate([ep, er * rot_weight], axis=1)
            Jw = W @ J
            JJt = Jw @ np.swapaxes(Jw, 1, 2) + (damping**2) * np.eye(6)
            dq = np.einsum("nji,nj->ni", Jw, np.linalg.solve(JJt, e[..., None])[..., 0])
            if nullspace_target is not None and nullspace_gain > 0:
                Jpinv = np.swapaxes(Jw, 1, 2) @ np.linalg.inv(JJt)
                N = np.eye(self.dof) - Jpinv @ Jw
                dq += nullspace_gain * np.einsum("nij,nj->ni", N, nullspace_target[None] - q[idx])
            scale = np.maximum(1.0, np.abs(dq).max(axis=1) / step_limit)
            q[idx] = np.clip(q[idx] + dq / scale[:, None], lo, hi)
        # final error evaluation
        T = self.fk(q)
        pos_err = np.linalg.norm(T_target[:, :3, 3] - T[:, :3, 3], axis=1)
        rot_err = np.linalg.norm(rotvec_error(T_target[:, :3, :3], T[:, :3, :3]), axis=1)
        success = (pos_err < pos_tol * 10) & (rot_err < rot_tol * 10)
        return q, success, pos_err, rot_err


# ---------------------------------------------------------------------- URDF
def _floats(s: str | None, n: int, default: float = 0.0) -> np.ndarray:
    if s is None:
        return np.full(n, default)
    return np.array([float(x) for x in s.split()])


def chain_from_urdf(path: str | pathlib.Path, base_link: str, tip_link: str, name: str | None = None) -> SerialChain:
    """Build the chain base_link -> tip_link from a URDF file (link names may be given by suffix)."""
    root = ET.parse(str(path)).getroot()
    links = [l.get("name") for l in root.findall("link")]

    def resolve(n: str) -> str:
        if n in links:
            return n
        # links carry a robot-specific prefix (e.g. "<robot_sn>_link1"); pick the shortest prefix
        cands = sorted((l for l in links if l.endswith("_" + n)), key=len)
        if not cands or (len(cands) > 1 and len(cands[0]) == len(cands[1])):
            raise KeyError(f"link {n!r} not found uniquely in {path}: {cands}")
        return cands[0]

    base_link, tip_link = resolve(base_link), resolve(tip_link)
    by_child = {}
    for j in root.findall("joint"):
        by_child[j.find("child").get("link")] = j
    path_joints = []
    link = tip_link
    while link != base_link:
        if link not in by_child:
            raise KeyError(f"no path from {base_link} to {tip_link}")
        j = by_child[link]
        path_joints.append(j)
        link = j.find("parent").get("link")
    joints = []
    for j in reversed(path_joints):
        o = j.find("origin")
        xyz = _floats(o.get("xyz") if o is not None else None, 3)
        rpy = _floats(o.get("rpy") if o is not None else None, 3)
        ax = j.find("axis")
        axis = _floats(ax.get("xyz") if ax is not None else None, 3, 0.0) if ax is not None else np.array([1.0, 0, 0])
        lim = j.find("limit")
        jt = j.get("type")
        lower = float(lim.get("lower", -np.inf)) if lim is not None and jt != "continuous" else -np.inf
        upper = float(lim.get("upper", np.inf)) if lim is not None and jt != "continuous" else np.inf
        vel = float(lim.get("velocity", np.inf)) if lim is not None else np.inf
        joints.append(ChainJoint(j.get("name"), jt, rpy_xyz_to_matrix(rpy, xyz), axis, lower, upper, vel))
    return SerialChain(joints, name=name or f"{base_link}->{tip_link}")


def chain_from_origins(spec: list[tuple], name: str) -> SerialChain:
    """spec: list of (name, type, xyz, rpy, axis, lower, upper, velocity)."""
    joints = [
        ChainJoint(n, t, rpy_xyz_to_matrix(rpy, xyz), np.asarray(ax, dtype=float), lo, hi, v)
        for (n, t, xyz, rpy, ax, lo, hi, v) in spec
    ]
    return SerialChain(joints, name=name)
