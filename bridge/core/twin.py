"""KinematicTwin backend: Enlight L kinematics only (generated URDF + IK with joint limits), with an
optional first-order tracking lag. No dynamics, no contacts, no cameras.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib

import numpy as np

from bridge.core.interface import ArmState, RobotInterface
from bridge.core.kinematics import SerialChain, chain_from_urdf
from bridge.core.transforms import matrix_to_pose7, pose7_to_matrix

ASSETS = pathlib.Path(__file__).resolve().parents[1] / "assets"

# Reference posture (flange at (0.4009, 0, 0.1202) m); a convenient home pose.
ENLIGHT_REFERENCE_Q = np.array([0.0, -0.69813, 0.0, 1.570796, 0.0, -0.872665, 0.0])


def enlight_chain(with_gripper: bool = True, use_soft_limits: bool = True) -> SerialChain:
    """Enlight L chain base_link -> grav_tcp (or flange). Soft joint limits from
    flexiv_description config/Enlight-L/joint_limits.yaml are used for IK by default."""
    if with_gripper:
        chain = chain_from_urdf(ASSETS / "enlight_l_grav.urdf", "base_link", "grav_tcp", name="enlight_l->grav_tcp")
    else:
        chain = chain_from_urdf(ASSETS / "enlight_l.urdf", "base_link", "flange", name="enlight_l->flange")
    if use_soft_limits:
        soft = np.array([6.2832, 2.0944, 6.2832, 2.0944, 6.2832, 2.0944, 6.2832])
        chain.lower = np.maximum(chain.lower, -soft)
        chain.upper = np.minimum(chain.upper, soft)
    return chain


@dataclasses.dataclass
class TwinArm:
    chain: SerialChain
    q: np.ndarray
    q_target: np.ndarray
    width: float = 0.1
    width_target: float = 0.1
    last_ik_ok: bool = True
    last_ik_pos_err: float = 0.0
    last_ik_rot_err: float = 0.0


class KinematicTwin(RobotInterface):
    def __init__(
        self,
        arm_ids: tuple[str, ...] = ("arm",),
        q0: np.ndarray | None = None,
        tau_arm: float = 0.0,
        tau_gripper: float = 0.0,
        ik_kwargs: dict | None = None,
    ):
        """tau_*: first-order time constants (s); 0 means targets are reached instantly."""
        self._arms = {}
        for a in arm_ids:
            chain = enlight_chain(True)
            q = np.array(ENLIGHT_REFERENCE_Q if q0 is None else q0, dtype=float)
            self._arms[a] = TwinArm(chain, q.copy(), q.copy())
        self.tau_arm, self.tau_gripper = tau_arm, tau_gripper
        self.ik_kwargs = {"max_iters": 60, "limit_margin": 0.02} | (ik_kwargs or {})
        self.t = 0.0
        self.history: list[dict] = []

    @property
    def arm_ids(self) -> tuple[str, ...]:
        return tuple(self._arms)

    def get_state(self, arm_id: str) -> ArmState:
        a = self._arms[arm_id]
        return ArmState(
            arm_id,
            matrix_to_pose7(a.chain.fk(a.q)),
            a.q.copy(),
            float(a.width),
            self.t,
            {"ik_ok": a.last_ik_ok, "ik_pos_err": a.last_ik_pos_err, "ik_rot_err": a.last_ik_rot_err},
        )

    def get_images(self) -> dict[str, np.ndarray]:
        return {}

    def send_target(self, arm_id: str, tcp_pose: np.ndarray, gripper_width: float) -> None:
        a = self._arms[arm_id]
        q, ok, pe, re = a.chain.ik(pose7_to_matrix(np.asarray(tcp_pose))[None], a.q_target[None], **self.ik_kwargs)
        a.q_target = q[0]
        a.last_ik_ok, a.last_ik_pos_err, a.last_ik_rot_err = bool(ok[0]), float(pe[0]), float(re[0])
        a.width_target = float(gripper_width)
        if self.tau_arm <= 0:
            a.q = a.q_target.copy()
        if self.tau_gripper <= 0:
            a.width = a.width_target

    def step(self, dt: float) -> None:
        """Advance the first-order lag by dt seconds."""
        self.t += dt
        for a in self._arms.values():
            if self.tau_arm > 0:
                a.q += (1 - np.exp(-dt / self.tau_arm)) * (a.q_target - a.q)
            if self.tau_gripper > 0:
                a.width += (1 - np.exp(-dt / self.tau_gripper)) * (a.width_target - a.width)

    def stop(self, arm_id: str | None = None) -> None:
        for k, a in self._arms.items():
            if arm_id is None or k == arm_id:
                a.q_target = a.q.copy()
                a.width_target = a.width


class KinematicTwinBatch:
    """N independent Enlight arms with exactly the KinematicTwin math, vectorised: IK on every new target, seeded with the previous joint target and using the same ik_kwargs, then a
    first-order lag in joint space. bridge/tests/test_adapters.py checks it against KinematicTwin."""

    def __init__(self, n: int, q0: np.ndarray | None = None, tau_arm: float = 0.0, ik_kwargs: dict | None = None):
        self.chain = enlight_chain(True)
        q0 = ENLIGHT_REFERENCE_Q if q0 is None else np.asarray(q0, dtype=float)
        self.q = np.array(np.broadcast_to(q0, (n, 7)), dtype=float)
        self.q_target = self.q.copy()
        self.tau_arm = tau_arm
        self.ik_kwargs = {"max_iters": 60, "limit_margin": 0.02} | (ik_kwargs or {})
        self.ik_ok = np.ones(n, dtype=bool)
        self.ik_pos_err = np.zeros(n)
        self.ik_rot_err = np.zeros(n)

    def tcp(self) -> np.ndarray:
        return self.chain.fk(self.q)

    def send_targets(self, T_target: np.ndarray, mask: np.ndarray | None = None) -> None:
        idx = np.arange(len(self.q)) if mask is None else np.nonzero(mask)[0]
        if idx.size == 0:
            return
        q, ok, pe, re = self.chain.ik(np.asarray(T_target)[idx], self.q_target[idx], **self.ik_kwargs)
        self.q_target[idx] = q
        self.ik_ok[idx], self.ik_pos_err[idx], self.ik_rot_err[idx] = ok, pe, re
        if self.tau_arm <= 0:
            self.q[idx] = q

    def step(self, dt: float, mask: np.ndarray | None = None) -> None:
        if self.tau_arm <= 0:
            return
        a = 1 - np.exp(-dt / self.tau_arm)
        if mask is None:
            self.q += a * (self.q_target - self.q)
        else:
            self.q[mask] += a * (self.q_target[mask] - self.q[mask])
