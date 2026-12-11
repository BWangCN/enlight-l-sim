"""SafetyEnvelope: applied to every canonical command before it reaches any backend.

Checks (all in the arm's base frame):
  * workspace box for the TCP position,
  * maximum translation and rotation per command (relative to the measured TCP pose),
  * velocity caps (translation / rotation per command divided by the command period),
  * gripper width range.
Violations are clamped and logged; with ``on_violation="raise"`` a SafetyViolation is raised instead.
"""

from __future__ import annotations

import dataclasses
import logging

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from bridge.core.transforms import canonical_quat, quat_wxyz_to_xyzw, quat_xyzw_to_wxyz

log = logging.getLogger(__name__)


class SafetyViolation(RuntimeError):
    pass


@dataclasses.dataclass(frozen=True)
class SafetyConfig:
    workspace_min: tuple[float, float, float] = (0.20, -0.45, 0.02)
    workspace_max: tuple[float, float, float] = (0.75, 0.45, 0.70)
    max_translation_per_cmd: float = 0.03  # m
    max_rotation_per_cmd: float = 0.15  # rad
    max_linear_vel: float = 0.25  # m/s
    max_angular_vel: float = 1.0  # rad/s
    gripper_min: float = 0.0  # m
    gripper_max: float = 0.100  # m (Grav stroke, flexiv_description gripper_types / finger_width_joint)
    nominal_dt: float = 1.0 / 15.0  # s, used when no command period is known
    on_violation: str = "clamp"  # "clamp" | "raise"

    @staticmethod
    def from_dict(d: dict) -> SafetyConfig:
        fields = {f.name for f in dataclasses.fields(SafetyConfig)}
        kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in fields}
        return SafetyConfig(**kw)


@dataclasses.dataclass
class Violation:
    kind: str
    requested: float
    allowed: float


class SafetyEnvelope:
    def __init__(self, cfg: SafetyConfig | None = None, arm_id: str = "arm"):
        self.cfg = cfg or SafetyConfig()
        self.arm_id = arm_id
        self.log: list[list[Violation]] = []  # one entry per command (empty list = no violation)

    def apply(
        self, current_pose: np.ndarray, target_pose: np.ndarray, gripper_width: float, dt: float | None = None
    ) -> tuple[np.ndarray, float, list[Violation]]:
        c = self.cfg
        dt = c.nominal_dt if dt is None or dt <= 0 else dt
        cur = np.asarray(current_pose, dtype=float)
        tgt = np.asarray(target_pose, dtype=float).copy()
        if tgt.shape != (7,) or not np.all(np.isfinite(tgt)):
            raise SafetyViolation(f"[{self.arm_id}] malformed target pose {target_pose!r}")
        tgt[3:] = canonical_quat(tgt[3:])
        viol: list[Violation] = []

        # 1. workspace box
        lo, hi = np.array(c.workspace_min), np.array(c.workspace_max)
        clipped = np.clip(tgt[:3], lo, hi)
        if np.any(clipped != tgt[:3]):
            viol.append(Violation("workspace", float(np.abs(clipped - tgt[:3]).max()), 0.0))
            tgt[:3] = clipped

        # 2./3. translation per command and linear velocity
        max_dp = min(c.max_translation_per_cmd, c.max_linear_vel * dt)
        dp = tgt[:3] - cur[:3]
        n = float(np.linalg.norm(dp))
        if n > max_dp:
            viol.append(Violation("translation_step", n, max_dp))
            tgt[:3] = cur[:3] + dp * (max_dp / n)

        # rotation per command and angular velocity
        max_dr = min(c.max_rotation_per_cmd, c.max_angular_vel * dt)
        r_cur = R.from_quat(quat_wxyz_to_xyzw(cur[3:]))
        r_tgt = R.from_quat(quat_wxyz_to_xyzw(tgt[3:]))
        ang = float((r_tgt * r_cur.inv()).magnitude())
        if ang > max_dr:
            viol.append(Violation("rotation_step", ang, max_dr))
            r_new = Slerp([0.0, 1.0], R.concatenate([r_cur, r_tgt]))([max_dr / ang])[0]
            tgt[3:] = canonical_quat(quat_xyzw_to_wxyz(r_new.as_quat()))

        # 4. gripper range
        w = float(gripper_width)
        if not np.isfinite(w):
            raise SafetyViolation(f"[{self.arm_id}] non-finite gripper width")
        w_clamped = float(np.clip(w, c.gripper_min, c.gripper_max))
        if w_clamped != w:
            viol.append(Violation("gripper_range", w, w_clamped))

        self.log.append(viol)
        if viol:
            msg = ", ".join(f"{v.kind} ({v.requested:.4g} -> {v.allowed:.4g})" for v in viol)
            if c.on_violation == "raise":
                raise SafetyViolation(f"[{self.arm_id}] {msg}")
            log.warning("[%s] safety clamp: %s", self.arm_id, msg)
        return tgt, w_clamped, viol
