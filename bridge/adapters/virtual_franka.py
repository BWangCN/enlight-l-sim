"""virtual_franka adapter (pi05_droid and other policies that output Franka joint velocities).

A virtual Franka joint state q_v stands in for the DROID robot:
  * the policy's joint-position input is q_v (and the Grav width mapped to DROID's gripper position);
  * each joint-velocity action v goes through DROID's exact control law: ``joint_velocity_to_delta``
    (scale down if max|v| > 1, then delta = 0.2 * v rad per 15 Hz step). In DROID the delta is added to the
    measured joint position, and q + delta is sent to the robot as its desired joint position
    (droid/franka/robot.py create_action_dict / update_joints);
  * FK of q_v gives the flange pose. The alignment (tip and base) turns it into the canonical Enlight TCP
    target;
  * if FK(q_v) and the measured Enlight tip drift apart by more than resync_pos_m / resync_rot_rad, q_v
    is re-synchronised by Franka IK, seeded with q_v, to the measured tip. The client calls ``maybe_resync``
    before every policy request (every 8 steps for pi05_droid), so the policy never sees a q_v
    that disagrees with the robot by more than the thresholds. Franka joint limits are always
    respected (IK and q_v are clamped to DROID's limits).

How q_v advances after an action is the ``state_update`` choice (bridge/configs/alignment.yaml):
  * "target": q_v <- q_v + delta. The literal reading: the virtual robot reaches DROID's desired joint position
    in one control period.
  * "franka_response": q_v <- q_v + gain * delta. ``gain`` is the per-joint fraction of the commanded delta
    that DROID's Franka actually covered in one control period (a least-squares fit on the droid_100 sample,
    bridge/scripts/droid_replay.py; the values are in bridge/configs/alignment.yaml). The virtual state therefore
    follows the motion DROID recorded.
  * "franka_response_bias": q_v <- q_v + model(q_v, delta), the per-step joint motion predicted by the
    bias-corrected response model fitted by bridge/scripts/fit_response_bias.py. Its parameters, the fit script,
    the data hash and the cross-validation scores are in bridge/configs/virtual_franka_bias.json
    (``ResponseBias``). Not the default (alignment.yaml).
On the DROID data the first two differ by a factor of about 4 (gain about 0.22-0.30).

Absolute-target form (``apply_target``, for policies that output joint targets): the per-step command is
d = q_target - q_v instead of delta(v), the same quantity, since DROID's delta is also target minus position
(create_action_dict). "target": q_v <- q_target; "franka_response": q_v <- q_v + gain * d;
"franka_response_bias": q_v <- q_v + model(q_v, d). ``ResponseBias.rest_offset`` gives the model's offset in
joint-target units: the command d0(q) at which it predicts no motion (the arm rests d0 away from its target).
"""

from __future__ import annotations

import json
import pathlib

import numpy as np

from bridge.adapters.alignment import Alignment
from bridge.adapters.franka import PANDA_Q_LOWER, PANDA_Q_UPPER, droid_joint_velocity_to_delta, panda_flange_chain
from bridge.core.transforms import matrix_to_pose7, pose7_to_matrix, rotation_angle_between

STATE_UPDATES = ("target", "franka_response", "franka_response_bias")
DEFAULT_BIAS_FILE = pathlib.Path(__file__).resolve().parents[1] / "configs" / "virtual_franka_bias.json"
BIAS_MODELS = ("gain_offset", "gain_gravity_offset", "gain_trig_offset", "deadband_offset")
_Z = np.array([0.0, 0.0, 1.0])


class ResponseBias:
    """The bias-corrected response model, read from its config file (written by bridge/scripts/fit_response_bias.py).

    Per joint j, for the command d_j (delta(v)_j, or q_target_j - q_j in the absolute-target form):
        motion_j = coef_j[0] * u_j + coef_j[1:] . features_j(q)
    u_j = d_j for gain_offset, gain_gravity_offset and gain_trig_offset, and the dead-band input
    sign(d_j) max(|d_j| - w_j, 0) for deadband_offset. features_j(q): gain_offset and deadband_offset [1];
    gain_gravity_offset [1, z . Jv_j(q), R8(q)^T (z x a_j(q))] (flange = panda_link8, base frame, z vertical);
    gain_trig_offset [1, sin q, cos q]. This is an independent implementation of the fit script's ``Model.predict``
    (bridge/tests/test_virtual_franka_bias.py checks that both agree).
    """

    def __init__(self, path: str | pathlib.Path | None = None):
        self.path = pathlib.Path(path) if path else DEFAULT_BIAS_FILE
        cfg = json.loads(self.path.read_text())
        p = cfg.get("parameters")
        if not p:
            raise ValueError(f"{self.path}: no model parameters (model={cfg.get('model')!r})")
        self.config = cfg
        self.model = p["name"]
        if self.model not in BIAS_MODELS:
            raise ValueError(f"unknown bias model {self.model!r}, expected one of {BIAS_MODELS}")
        self.coef = np.asarray(p["coef_per_joint"], dtype=float)  # (7, k)
        self.w = np.asarray(p.get("deadband_w_rad") or np.zeros(7), dtype=float)
        self.meets_all_criteria = bool(cfg.get("meets_all_criteria"))
        self._chain = panda_flange_chain() if self.model == "gain_gravity_offset" else None

    @property
    def gain(self) -> np.ndarray:
        return self.coef[:, 0].copy()

    def offset(self, q: np.ndarray) -> np.ndarray:
        """Predicted motion at zero command (rad per step), (N, 7)."""
        q = np.atleast_2d(np.asarray(q, dtype=float))
        out = np.tile(self.coef[:, 1], (len(q), 1))
        if self.model == "gain_gravity_offset":
            J, T = self._chain.jacobian(q)
            Jv, A, R8 = J[:, :3, :], J[:, 3:, :], T[:, :3, :3]
            zxa = np.cross(_Z[None, :, None], A, axis=1)  # z x a_j for every joint: (N, 3, 7)
            f = np.einsum("nki,nkj->nij", R8, zxa)  # R8^T (z x a_j)
            feats = np.concatenate([(_Z @ Jv)[:, None, :], f], axis=1).transpose(0, 2, 1)  # (N, 7, 4)
            out = out + np.einsum("nja,ja->nj", feats, self.coef[:, 2:6])
        elif self.model == "gain_trig_offset":
            out = out + np.concatenate([np.sin(q), np.cos(q)], axis=1) @ self.coef[:, 2:16].T
        return out

    def step(self, q: np.ndarray, d: np.ndarray) -> np.ndarray:
        """Predicted per-step joint motion (rad), (N, 7), for configurations q and commands d."""
        d = np.atleast_2d(np.asarray(d, dtype=float))
        u = np.sign(d) * np.maximum(np.abs(d) - self.w, 0.0) if self.model == "deadband_offset" else d
        return self.coef[:, 0] * u + self.offset(q)

    def rest_offset(self, q: np.ndarray) -> np.ndarray:
        """The offset in joint-target units: the command d0(q) for which the model predicts no motion, (N, 7)."""
        b = self.offset(q)
        r = -b / self.coef[:, 0]
        if self.model == "deadband_offset":
            r = np.sign(r) * (np.abs(r) + self.w)
        return r


class VirtualFranka:
    def __init__(self, alignment: Alignment, q0: np.ndarray, state_update: str | None = None,
                 gain: np.ndarray | None = None, resync_pos_m: float | None = None, resync_rot_rad: float | None = None,
                 bias: ResponseBias | str | pathlib.Path | None = None):
        vf = alignment.virtual_franka
        self.al = alignment
        self.chain = panda_flange_chain()
        self.state_update = state_update or vf["state_update"]
        if self.state_update not in STATE_UPDATES:
            raise ValueError(f"state_update must be one of {STATE_UPDATES}")
        self.gain = np.asarray(vf["response_gain"] if gain is None else gain, dtype=float)
        self.bias = None
        if self.state_update == "franka_response_bias":
            self.bias = bias if isinstance(bias, ResponseBias) else ResponseBias(bias)
        self.resync_pos_m = vf["resync_pos_m"] if resync_pos_m is None else resync_pos_m
        self.resync_rot_rad = vf["resync_rot_rad"] if resync_rot_rad is None else resync_rot_rad
        self.q_v = np.clip(np.asarray(q0, dtype=float), PANDA_Q_LOWER, PANDA_Q_UPPER)
        self.n_resync = 0
        self.n_steps = 0

    # ------------------------------------------------------------------ policy side
    def policy_state(self, gripper_width: float) -> tuple[np.ndarray, float]:
        """(joint_position (7,), DROID gripper position) for the policy request."""
        return self.q_v.copy(), float(self.al.width_to_gripper(gripper_width))

    def flange_pose(self) -> np.ndarray:
        return self.chain.fk(self.q_v)

    def tcp_target(self) -> np.ndarray:
        """Canonical target pose7 for the current q_v."""
        return matrix_to_pose7(self.al.link8_to_canonical(self.flange_pose()))

    # ------------------------------------------------------------------ actions
    def _advance(self, d: np.ndarray, q_target: np.ndarray | None = None) -> None:
        if self.state_update == "target":
            q_new = self.q_v + d if q_target is None else np.asarray(q_target, dtype=float)
        elif self.state_update == "franka_response":
            q_new = self.q_v + self.gain * d
        else:
            q_new = self.q_v + self.bias.step(self.q_v, d)[0]
        self.q_v = np.clip(q_new, PANDA_Q_LOWER, PANDA_Q_UPPER)
        self.n_steps += 1

    def apply(self, joint_velocity: np.ndarray, gripper: float) -> tuple[np.ndarray, float]:
        """Apply one executed action (in the form the DROID client sends) and return (pose7, width)."""
        self._advance(droid_joint_velocity_to_delta(np.asarray(joint_velocity, dtype=float)))
        return self.tcp_target(), float(self.al.gripper_to_width(gripper))

    def apply_target(self, q_target: np.ndarray, gripper: float) -> tuple[np.ndarray, float]:
        """Absolute-target form: one control period towards the joint target q_target (rad); returns (pose7, width)."""
        q_target = np.asarray(q_target, dtype=float)
        self._advance(q_target - self.q_v, q_target)
        return self.tcp_target(), float(self.al.gripper_to_width(gripper))

    def drift(self, measured_tcp_pose7: np.ndarray) -> tuple[float, float]:
        """(position m, rotation rad) between FK(q_v) and the measured tip, both in DROID's frame."""
        T_meas = self.al.canonical_to_link8(pose7_to_matrix(np.asarray(measured_tcp_pose7, dtype=float)))
        T_v = self.flange_pose()
        return float(np.linalg.norm(T_meas[:3, 3] - T_v[:3, 3])), float(rotation_angle_between(T_meas[:3, :3], T_v[:3, :3]))

    def maybe_resync(self, measured_tcp_pose7: np.ndarray) -> bool:
        dp, dr = self.drift(measured_tcp_pose7)
        if dp <= self.resync_pos_m and dr <= self.resync_rot_rad:
            return False
        self.resync(measured_tcp_pose7)
        return True

    def resync(self, measured_tcp_pose7: np.ndarray) -> None:
        T_meas = self.al.canonical_to_link8(pose7_to_matrix(np.asarray(measured_tcp_pose7, dtype=float)))
        q, ok, pe, re = self.chain.ik(T_meas[None], self.q_v[None], max_iters=100)
        self.q_v = np.clip(q[0], PANDA_Q_LOWER, PANDA_Q_UPPER)
        self.n_resync += 1
        self.last_resync = {"ok": bool(ok[0]), "pos_err_m": float(pe[0]), "rot_err_rad": float(re[0])}
