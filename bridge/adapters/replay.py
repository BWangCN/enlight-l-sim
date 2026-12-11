"""Batched, model-free replays of recorded DROID episodes through the adapters into the Enlight twin.

Used by bridge/scripts/droid_replay.py (retargeting over a grid of base offsets) and
bridge/scripts/closed_loop_replay.py (closed loop with tracking lag). Many (base offset, episode) pairs run at once.
The math is the same as the single-arm classes (``KinematicTwin``, ``DeltaEefAdapter``, ``VirtualFranka``);
bridge/tests/test_adapters.py checks the equivalence.

Paths:
  * absolute: every recorded flange pose mapped to a canonical TCP target (geometry only, no adapter logic);
  * delta_eef: the lap_3b client loop. Every ``REPLAN`` = 8 steps (the open-loop horizon) it reads the twin's
    measured TCP, maps it into DROID's frame, takes the oracle LAP chunk (training-label definition,
    bridge/policies/labels.py) at the recording index of the current control step, converts it relative to the
    measured pose (body frame; ``add_euler`` of lap@3958d14 scripts/real_robot/helpers.py, written anew and
    batched), and sends one target per 15 Hz step;
  * virtual_franka: q_v starts at the recorded joints. Every ``resync_every`` steps (default 8, the pi05 client's
    open-loop horizon) it checks for drift against the twin's measured tip and re-synchronises by Franka IK if
    needed, as the client does before it builds a request. Every step it applies the recorded joint-velocity
    action through DROID's joint_velocity_to_delta (state update "target", "franka_response" or
    "franka_response_bias", bridge/adapters/virtual_franka.py), and sends canonical FK(q_v). The action recorded
    at step t-1 drives step t -> t+1, which is how DROID's collection loop applied it (the one-step analysis of
    bridge/scripts/droid_replay.py), so the replay can be compared with the recorded path step for step.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy.spatial.transform import Rotation as R

from bridge.adapters.franka import PANDA_Q_LOWER, PANDA_Q_UPPER, droid_cartesian_to_T, droid_joint_velocity_to_delta, panda_flange_chain
from bridge.adapters.virtual_franka import STATE_UPDATES, ResponseBias
from bridge.core.transforms import inv_T, make_T, rotation_angle_between
from bridge.core.twin import ENLIGHT_REFERENCE_Q, KinematicTwinBatch, enlight_chain
from bridge.policies import labels

DT = 1.0 / 15.0
REPLAN = 8  # open-loop horizon of both reference clients (pi05: open_loop_horizon = 8; LAP: CHUNK_STEPS = 8)


@dataclasses.dataclass
class Recorded:
    index: np.ndarray  # (E,) DROID episode indices
    length: np.ndarray  # (E,)
    T_link8: np.ndarray  # (E, Tmax, 4, 4) observed flange poses (padded with the last pose)
    q: np.ndarray  # (E, Tmax, 7) observed joint positions (padded)
    v: np.ndarray  # (E, Tmax, 7) recorded joint-velocity actions (padded with 0)
    lap_chunks: np.ndarray  # (E, Tmax, REPLAN, 7) oracle LAP chunks (first 8 elements)

    @property
    def E(self) -> int:
        return len(self.length)

    @property
    def Tmax(self) -> int:
        return self.T_link8.shape[1]


def load_recorded(eps) -> Recorded:
    E, Tmax = len(eps), max(e.length for e in eps)
    T_link8 = np.tile(np.eye(4), (E, Tmax, 1, 1))
    q = np.zeros((E, Tmax, 7))
    v = np.zeros((E, Tmax, 7))
    ch = np.zeros((E, Tmax, REPLAN, 7))
    for i, ep in enumerate(eps):
        L = ep.length
        T = droid_cartesian_to_T(ep.cartesian_position)
        T_link8[i, :L], T_link8[i, L:] = T, T[-1]
        q[i, :L], q[i, L:] = ep.joint_position, ep.joint_position[-1]
        v[i, :L] = ep.act_joint_velocity
        c = labels.lap_label_chunks(ep.cartesian_position, ep.act_gripper_position)[:, :REPLAN]
        ch[i, :L], ch[i, L:] = c, c[-1]
    return Recorded(np.array([e.index for e in eps]), np.array([e.length for e in eps]), T_link8, q, v, ch)


def offset_frames(offsets: np.ndarray, E: int) -> tuple[np.ndarray, np.ndarray]:
    """(G, 3) Enlight base positions in the Franka base -> per-chain T_F_E and inv(T_F_E), chain n = g * E + e."""
    G = len(offsets)
    T_F_E = np.tile(np.eye(4), (G, 1, 1))
    T_F_E[:, :3, 3] = offsets
    T_F_E = np.repeat(T_F_E, E, axis=0)
    return T_F_E, inv_T(T_F_E)


def enlight_initial_ik(chain, T_target: np.ndarray, iters: int = 300) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Robust first solve: three seeds around the reference posture, base joint turned towards the target."""
    n = len(T_target)
    yaw = np.arctan2(T_target[:, 1, 3], T_target[:, 0, 3])
    best = None
    for dq4, dq6 in ((0.0, 0.0), (-0.5, 0.4), (0.4, -0.4)):
        seed = np.tile(ENLIGHT_REFERENCE_Q, (n, 1))
        seed[:, 0], seed[:, 3], seed[:, 5] = yaw, seed[:, 3] + dq4, seed[:, 5] + dq6
        q, ok, pe, re = chain.ik(T_target, seed, max_iters=iters, limit_margin=0.02)
        score = pe + 0.3 * re
        if best is None:
            best = [q, ok, pe, re, score]
        else:
            m = score < best[4]
            for k, x in enumerate((q, ok, pe, re, score)):
                best[k][m] = x[m]
    return best[0], best[1], best[2], best[3]


def _euler_to_matrix(e: np.ndarray) -> np.ndarray:
    return R.from_euler("xyz", e.reshape(-1, 3)).as_matrix().reshape(e.shape[:-1] + (3, 3))


def simulate(rec: Recorded, alignment, offsets: np.ndarray, path: str, tau: float = 0.0,
             state_update: str = "franka_response", resync_every: int = REPLAN, settle_s: float = 1.0,
             log_positions: bool = True, bias=None) -> dict:
    """Run every (offset, episode) pair through one path in closed loop on the twin's own state.

    Time convention: twin_pos[:, t] is the twin TCP at recording time t. At step t the path sends the target
    for t+1, the twin moves for one control period, and the result is compared with the recorded tip at t+1.

    Returns per-chain (n = g * E + e) statistics: target reachability (IK success within the Enlight soft joint
    limits), IK residual, path error against the recorded tip (canonical frame), re-synchronisations, and,
    if log_positions, the full position logs (twin_pos (N, Tmax + S, 3), target_pos, rec_pos, chunk_start).
    """
    E, Tmax = rec.E, rec.Tmax
    N = len(offsets) * E
    T_F_E, T_E_F = offset_frames(np.asarray(offsets, dtype=float), E)
    T_l8_tcp = alignment.T_link8_tcp
    T_tcp_l8 = inv_T(T_l8_tcp)
    ep = np.tile(np.arange(E), len(offsets))
    length = rec.length[ep]
    S = int(round(settle_s / DT))

    def rec_T(t, sel):  # recorded tip at index t as a canonical TCP pose
        return T_E_F[sel] @ rec.T_link8[ep[sel], np.minimum(t, length[sel] - 1)] @ T_l8_tcp

    def to_link8(T_tcp, sel):
        return T_F_E[sel] @ T_tcp @ T_tcp_l8

    all_idx = np.arange(N)
    twin = KinematicTwinBatch(N, tau_arm=tau)
    q0, ok0, pe0, _ = enlight_initial_ik(twin.chain, rec_T(0, all_idx))
    twin.q[:], twin.q_target[:] = q0, q0

    valid = np.arange(Tmax)[None] < (length[:, None] - 1)  # step t sends the target for t+1
    ik_ok = np.ones((N, Tmax), dtype=bool)
    ik_pe = np.zeros((N, Tmax), dtype=np.float32)
    path_err_sum = np.zeros(N)
    path_err_max = np.zeros(N)
    n_resync = np.zeros(N, dtype=int)
    max_joint_step = np.zeros(N)
    resync_log = []
    if log_positions:
        twin_pos = np.full((N, Tmax + S, 3), np.nan)
        rec_pos = np.full((N, Tmax, 3), np.nan)
        target_pos = np.full((N, Tmax, 3), np.nan)
        chunk_start = np.zeros((N, Tmax), dtype=bool)
        twin_pos[:, 0] = twin.tcp()[:, :3, 3]
        for t in range(Tmax):
            rec_pos[:, t] = rec_T(t, all_idx)[:, :3, 3]
    if path == "virtual_franka":
        if state_update not in STATE_UPDATES:
            raise ValueError(f"state_update must be one of {STATE_UPDATES}")
        if state_update == "franka_response_bias" and not isinstance(bias, ResponseBias):
            bias = ResponseBias(bias)  # None: bridge/configs/virtual_franka_bias.json
        franka = panda_flange_chain()
        q_v = rec.q[ep, 0].copy()
        gain = alignment.virtual_franka["response_gain"]
        thr_p, thr_r = alignment.virtual_franka["resync_pos_m"], alignment.virtual_franka["resync_rot_rad"]
    chunk_targets = np.tile(np.eye(4), (N, REPLAN, 1, 1))

    for t in range(Tmax):
        act = valid[:, t]
        if not act.any():
            break
        sel = np.nonzero(act)[0]
        if path == "absolute":
            target = rec_T(t + 1, sel)
        elif path == "delta_eef":
            if t % REPLAN == 0:
                T_meas = to_link8(twin.tcp()[sel], sel)
                ch = rec.lap_chunks[ep[sel], t]  # (n, 8, 7) label chunk at the recording index t
                T_tg = np.tile(np.eye(4), (len(sel), REPLAN, 1, 1))
                T_tg[:, :, :3, 3] = T_meas[:, None, :3, 3] + ch[..., :3]
                T_tg[:, :, :3, :3] = T_meas[:, None, :3, :3] @ _euler_to_matrix(ch[..., 3:6])  # add_euler: body frame
                chunk_targets[sel] = np.einsum("nij,nkjl->nkil", T_E_F[sel], T_tg) @ T_l8_tcp
                if log_positions:
                    chunk_start[sel, t] = True
            target = chunk_targets[sel, t % REPLAN]
        elif path == "virtual_franka":
            if t > 0 and t % resync_every == 0:
                T_meas = to_link8(twin.tcp()[sel], sel)
                T_v = franka.fk(q_v[sel])
                dp = np.linalg.norm(T_meas[:, :3, 3] - T_v[:, :3, 3], axis=1)
                dr = rotation_angle_between(T_meas[:, :3, :3], T_v[:, :3, :3])
                need = (dp > thr_p) | (dr > thr_r)
                if need.any():
                    ids = sel[need]
                    qn, _, _, _ = franka.ik(T_meas[need], q_v[ids], max_iters=100)
                    q_v[ids] = np.clip(qn, PANDA_Q_LOWER, PANDA_Q_UPPER)
                    n_resync[ids] += 1
                    resync_log.extend((int(i), t) for i in ids)
            if log_positions and t % REPLAN == 0:
                chunk_start[sel, t] = True
            v_prev = rec.v[ep[sel], t - 1] if t >= 1 else np.zeros((len(sel), 7))
            delta = droid_joint_velocity_to_delta(v_prev)
            if state_update == "target":
                step = delta
            elif state_update == "franka_response":
                step = gain * delta
            else:
                step = bias.step(q_v[sel], delta)
            q_v[sel] = np.clip(q_v[sel] + step, PANDA_Q_LOWER, PANDA_Q_UPPER)
            target = T_E_F[sel] @ franka.fk(q_v[sel]) @ T_l8_tcp
        else:
            raise ValueError(path)
        q_prev = twin.q[sel].copy()
        twin.send_targets(_full(N, target, sel), mask=act)
        twin.step(DT, mask=act)
        max_joint_step[sel] = np.maximum(max_joint_step[sel], np.abs(twin.q[sel] - q_prev).max(1))
        ik_ok[sel, t], ik_pe[sel, t] = twin.ik_ok[sel], twin.ik_pos_err[sel]
        p_now = twin.tcp()[sel, :3, 3]
        err = np.linalg.norm(p_now - rec_T(t + 1, sel)[:, :3, 3], axis=1)
        path_err_sum[sel] += err
        path_err_max[sel] = np.maximum(path_err_max[sel], err)
        if log_positions:
            twin_pos[sel, t + 1] = p_now
            target_pos[sel, t] = target[:, :3, 3]
    final_rec = rec_T(length - 1, all_idx)[:, :3, 3]
    out = {"init_ik_ok": ok0, "init_ik_pos_err": pe0, "valid": valid, "ik_ok": ik_ok, "ik_pos_err": ik_pe,
           "length": length, "ep": ep, "n_resync": n_resync, "resync_log": resync_log, "max_joint_step": max_joint_step,
           "path_err_mean": path_err_sum / np.maximum(valid.sum(1), 1), "path_err_max": path_err_max,
           "final_err_end": np.linalg.norm(twin.tcp()[:, :3, 3] - final_rec, axis=1) if not log_positions else
           np.linalg.norm(twin_pos[np.arange(N), length - 1] - final_rec, axis=1)}
    for s in range(S):  # settle: hold the last target
        twin.step(DT)
        if log_positions:
            twin_pos[:, Tmax + s] = twin.tcp()[:, :3, 3]
    out["final_err_settled"] = np.linalg.norm(twin.tcp()[:, :3, 3] - final_rec, axis=1)
    if log_positions:
        out.update({"twin_pos": twin_pos, "target_pos": target_pos, "rec_pos": rec_pos, "chunk_start": chunk_start})
    return out


def _full(N: int, T_sel: np.ndarray, sel: np.ndarray) -> np.ndarray:
    T = np.tile(np.eye(4), (N, 1, 1))
    T[sel] = T_sel
    return T
