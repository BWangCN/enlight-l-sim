"""Contact-force limit of the arm-swap experiment.

Mechanism: an admittance rule on the commanded tool target, evaluated at every physics sub-step (120 Hz) inside the
arm's joint controller, for both robots.
  - F = the force the scene exerts on the robot: the sum of the contact impulses of the previous physics sub-step
    between any robot link except the two base links (they stand on the table or the pad) and any body that is not
    part of the robot, divided by the sub-step. A held object squeezed between the two pads adds nothing (the two
    pad forces cancel); pushing it into the table does.
  - The tool target is shifted by an offset o (world frame, metres), applied to the joint drive targets as
    dq = J+ o (damped pseudo-inverse of the translational Jacobian at the tool point):
        |F| > F_set:  o <- o + GAIN (|F| - F_set) F/|F| dt     (retreat along the force on the robot; GAIN scaled
                                                                 inversely with the arm's joint stiffness)
        |F| < F_set - HYST:  |o| shrinks towards 0 at RELAX_CONTACT (in contact) or RELAX_FREE (|F| < 1 N)
    with F_set = SET_FRACTION x CONTACT_FORCE_LIMIT_N. In steady contact the force therefore settles between
    F_set - HYST and F_set; a moving target into a surface adds a transient that check_cell.py reports separately.
Counted per control step (the runner logs it): the largest |F| of its sub-steps and whether the limit acted (|o| > 0 or
|F| > F_set at any sub-step).
"""

from __future__ import annotations

import numpy as np

CONTACT_FORCE_LIMIT_N = 20.0  # N
SET_FRACTION = 0.9
HYST_N = 2.0
GAIN = 0.004  # m/(N s) at the Enlight's joint stiffness (4000 N m/rad); scaled by REF_STIFFNESS / stiffness for
# another robot, so that the loop gain GAIN * K_cart * dt stays the same (~0.5 at 120 Hz)
REF_STIFFNESS = 4000.0
RELAX_CONTACT = 0.02  # m/s
RELAX_FREE = 0.10  # m/s
FREE_N = 1.0
JAC_DAMPING = 1e-3


class ContactForceLimiter:
    """One per arm controller; CPU simulation with one environment (the arm-swap runs)."""

    def __init__(self, articulation, scene, chain, exclude_links: tuple[str, ...], limit_n: float = CONTACT_FORCE_LIMIT_N,
                 enabled: bool = True, joint_stiffness: float = REF_STIFFNESS):
        self.art = articulation
        self.scene = scene
        self.chain = chain  # bridge SerialChain from the robot base to the tool point (base axes = world axes)
        self.limit_n = float(limit_n)
        self.f_set = SET_FRACTION * self.limit_n
        self.enabled = enabled
        self.gain = GAIN * REF_STIFFNESS / float(joint_stiffness)
        names = set()
        for link in articulation.links:
            if link.name in exclude_links:
                continue
            for obj in link._objs:
                names.add(obj.entity.name)
        self._robot_entities = names
        self._all_robot = {obj.entity.name for link in articulation.links for obj in link._objs}
        self.offset = np.zeros(3)
        self.reset_step_stats()

    # ------------------------------------------------------------------ measurement
    def contact_force(self) -> np.ndarray:
        """Force (N, world frame) the scene exerted on the robot's links during the last physics sub-step."""
        dt = self.scene.px.timestep
        imp = np.zeros(3)
        for c in self.scene.px.get_contacts():
            n0, n1 = c.bodies[0].entity.name, c.bodies[1].entity.name
            r0, r1 = n0 in self._robot_entities, n1 in self._robot_entities
            if r0 == r1:
                continue
            if (n1 if r0 else n0) in self._all_robot:  # contact with an excluded robot link
                continue
            s = sum((p.impulse for p in c.points), np.zeros(3))
            imp += s if r0 else -s  # point impulses act on bodies[0]
        return imp / dt

    # ------------------------------------------------------------------ admittance rule
    def reset(self) -> None:
        self.offset = np.zeros(3)
        self.reset_step_stats()

    def reset_step_stats(self) -> None:
        self.step_max_force = 0.0
        self.step_active = False

    def update(self, q: np.ndarray, dt: float) -> np.ndarray | None:
        """Advance the rule by one sub-step at joint positions q (7,); returns the joint offset to add to the drive
        targets, or None when the offset is zero."""
        if not self.enabled:
            return None
        F = self.contact_force()
        f = float(np.linalg.norm(F))
        self.step_max_force = max(self.step_max_force, f)
        if f > self.f_set:
            self.offset = self.offset + self.gain * (f - self.f_set) * F / f * dt
            self.step_active = True
        elif f < self.f_set - HYST_N:
            n = float(np.linalg.norm(self.offset))
            if n > 0.0:
                rate = RELAX_FREE if f < FREE_N else RELAX_CONTACT
                self.offset = self.offset * max(0.0, n - rate * dt) / n
        if not np.any(self.offset):
            return None
        self.step_active = True
        J, _ = self.chain.jacobian(np.asarray(q, dtype=float)[None])
        Jp = J[0, :3]
        dq = Jp.T @ np.linalg.solve(Jp @ Jp.T + JAC_DAMPING ** 2 * np.eye(3), self.offset)
        return dq

    def get_state(self) -> np.ndarray:
        return self.offset.copy()

    def set_state(self, offset) -> None:
        self.offset = np.asarray(offset, dtype=float).reshape(3).copy()
