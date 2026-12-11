#!/usr/bin/env python3
"""Model-free replays of all 100 droid_100 episodes: mapping, one-step correlation, frame fit, retargeting.

    python -m bridge.scripts.droid_replay [--fig_dir DIR] [--quick]

1. Mapping and one-step semantics (virtual Franka, DROID's joint_velocity_to_delta):
   a. Mapping on data. DROID stores action_dict joint_position = q_action + joint_velocity_to_delta(v)
      (create_action_dict). act_joint_position[t] - delta(v_t) is compared with the recorded joints, as a robot
      state; alternative scalings are computed as controls.
   b. One-step per-joint correlation between the applied delta and the recorded joint motion that follows it:
      - literal: apply delta(v_t) at q[t], compare with q[t+1];
      - timing-corrected: DROID's collection loop sleeps and then steps, so action t is applied to the
        state at action time, q_act[t] = act_joint_position[t] - delta(v_t), which is ~ q[t+1]. The first
        recorded joint position after the action is applied is q[t+2]. Pearson correlation of
        delta(v_t) with q[t+2] - q_act[t], per joint, plus the least-squares gain and the error.
      Check (replay_check): pass if the timing-corrected correlation is above 0.9 on every joint.
2. Frame fit: one constant transform B with cartesian_position ~ FK_link8(q) @ B, and its residual. Check
   (replay_check): pass if the residual's 99th percentile is below 1 mm and 0.1 deg.
3. Retargeting: recorded tip paths through each path (absolute, delta_eef, virtual_franka) into the Enlight
   KinematicTwin (no lag), over a grid of Enlight base positions in the virtual Franka base frame: the fraction
   of targets reachable within the Enlight joint limits, the IK residual and the path error, and the best
   offset (the highest reachable fraction, ties broken by the mean IK residual).
4. Fidelity of the virtual Franka without the Enlight (virtual_franka_fidelity) and the systematic part of the
   franka_response residual (response_bias).
Writes $DATA_ROOT/eval/replay/droid_replay.json (droid_replay_quick.json with --quick) and figures in
$DATA_ROOT/eval/replay/figs/.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

import numpy as np
from scipy.spatial.transform import Rotation as R

from bridge.adapters import replay
from bridge.adapters.alignment import Alignment
from bridge.adapters.franka import PANDA_Q_LOWER, PANDA_Q_UPPER, droid_cartesian_to_T, droid_joint_velocity_to_delta, panda_flange_chain
from bridge.core.transforms import inv_T, rotation_angle_between
from bridge.policies import droid_data

DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])
ONE_STEP_CORR_MIN = 0.9  # check: the timing-corrected one-step correlation is above this on every joint
FRAME_FIT_POS_M = 1e-3  # "small": p99 residual below 1 mm ...
FRAME_FIT_ROT_DEG = 0.1  # ... and 0.1 deg
REACH_POS_M = 1e-3  # a target is reachable if IK (soft joint limits) ends within 1 mm and 0.57 deg (IK success)


def one_step(eps) -> dict:
    Q, Q_t1, Q_t2, V, QA, EP = [], [], [], [], [], []
    for i, ep in enumerate(eps):
        q, v, qa = ep.joint_position, ep.act_joint_velocity, ep.act_joint_position
        Q.append(q[:-2]); Q_t1.append(q[1:-1]); Q_t2.append(q[2:]); V.append(v[:-2]); QA.append(qa[:-2])
        EP.append(np.full(len(q) - 2, i))
    Q, Q_t1, Q_t2, V, QA, EP = map(np.concatenate, (Q, Q_t1, Q_t2, V, QA, EP))
    D = droid_joint_velocity_to_delta(V)  # bridge.adapters.franka == VirtualFranka.apply's law
    q_act = QA - D
    corr = lambda a, b: [float(np.corrcoef(a[:, j], b[:, j])[0, 1]) for j in range(7)]  # noqa: E731
    slope = lambda a, b: [float(a[:, j] @ b[:, j] / (a[:, j] @ a[:, j])) for j in range(7)]  # noqa: E731
    rms = lambda x: np.sqrt((x**2).mean(0)).tolist()  # noqa: E731
    # mapping: act_joint_position - q[t+1] regressed on v (expected slope 0.2 rad per unit, DROID 15 Hz step)
    mapping = {
        "max_abs_v": float(np.abs(V).max()), "fraction_scaled_down": float(np.mean(np.abs(V).max(1) > 1)),
        "fit_scale_rad_per_unit": slope(V, QA - Q_t1),
        "rms_residual_rad": {"delta=0.2v (DROID)": rms(QA - D - Q_t1), "delta=v/15 (control)": rms(QA - V / 15 - Q_t1),
                             "delta=v (control)": rms(QA - V - Q_t1)},
        "rms_one_step_motion_rad": rms(Q_t1 - Q),
        "corr_increments_(q_act-q[t])_vs_(q[t+1]-q[t])": corr(q_act - Q, Q_t1 - Q),
    }
    gain = slope(D, Q_t2 - q_act)
    res = {
        "n_transitions": int(len(D)), "n_episodes": len(eps),
        "mapping": mapping,
        "literal": {"definition": "corr(delta(v_t), q[t+1]-q[t]) per joint", "corr": corr(D, Q_t1 - Q),
                    "corr_positions_(q[t]+delta)_vs_q[t+1]": corr(Q + D, Q_t1),
                    "rms_err_rad_(q[t]+delta-q[t+1])": rms(Q + D - Q_t1), "slope": slope(D, Q_t1 - Q)},
        "timing_corrected": {"definition": "corr(delta(v_t), q[t+2]-q_act[t]), q_act[t] = act_joint_position[t]-delta(v_t)",
                             "corr": corr(D, Q_t2 - q_act), "slope": gain,
                             "corr_positions_(q_act+delta)_vs_q[t+2]": corr(q_act + D, Q_t2),
                             "rms_err_rad_(q_act+delta-q[t+2])": rms(q_act + D - Q_t2),
                             "rms_err_rad_(q_act+gain*delta-q[t+2])": rms(q_act + np.array(gain) * D - Q_t2),
                             "corr_obs_lag1_(q[t+2]-q[t+1])": corr(D, Q_t2 - Q_t1),
                             # the gain of the adapter's franka_response state update: q_v[t+1] = q_v[t] + gain * delta(v[t-1])
                             "state_update_gain": slope(D, Q_t2 - Q_t1)},
    }
    # per-episode spread of the checked correlation
    per_ep = []
    for i in np.unique(EP):
        m = EP == i
        if m.sum() >= 30:
            per_ep.append(corr(D[m], (Q_t2 - q_act)[m]))
    per_ep = np.array(per_ep)
    res["timing_corrected"]["per_episode_corr_median"] = np.nanmedian(per_ep, 0).tolist()
    res["timing_corrected"]["per_episode_corr_p10"] = np.nanpercentile(per_ep, 10, 0).tolist()
    res["timing_corrected"]["n_episodes_ge30_steps"] = int(len(per_ep))
    for k in ("literal", "timing_corrected"):
        res[k]["min_corr"] = float(min(res[k]["corr"]))
        res[k]["all_joints_above_0.9"] = bool(min(res[k]["corr"]) > ONE_STEP_CORR_MIN)
    return res


def frame_fit(eps) -> dict:
    chain = panda_flange_chain()
    q = np.concatenate([e.joint_position for e in eps])
    C = droid_cartesian_to_T(np.concatenate([e.cartesian_position for e in eps]))
    F = chain.fk(q)
    Bt = inv_T(F) @ C  # per-sample right transform
    rot = R.from_matrix(Bt[:, :3, :3]).mean()
    B = np.eye(4)
    B[:3, :3], B[:3, 3] = rot.as_matrix(), Bt[:, :3, 3].mean(0)

    def resid(Bm):
        P = F @ Bm
        pe = np.linalg.norm(P[:, :3, 3] - C[:, :3, 3], axis=1)
        re = np.degrees(rotation_angle_between(P[:, :3, :3], C[:, :3, :3]))
        return {"pos_m": {"mean": float(pe.mean()), "p99": float(np.percentile(pe, 99)), "max": float(pe.max())},
                "rot_deg": {"mean": float(re.mean()), "p99": float(np.percentile(re, 99)), "max": float(re.max())}}

    # float32 rounding of the recorded values (DROID computes the FK in torch float32 and stores float64)
    f32 = np.abs(C[:, :3, 3].astype(np.float32).astype(np.float64) - C[:, :3, 3]).max()
    fit = resid(B)
    small = fit["pos_m"]["p99"] < FRAME_FIT_POS_M and fit["rot_deg"]["p99"] < FRAME_FIT_ROT_DEG
    hand = np.eye(4)
    hand[:3, :3] = R.from_euler("z", -np.pi / 4).as_matrix()
    hand[2, 3] = 0.1034
    return {"n_samples": int(len(q)),
            "fitted_B": {"translation_m": B[:3, 3].tolist(), "rotation_deg": float(np.degrees(rot.magnitude())),
                         "rotvec": rot.as_rotvec().tolist()},
            "residual_fitted_B": fit, "residual_B_identity": resid(np.eye(4)),
            "residual_if_cartesian_were_panda_hand": resid(hand),
            "float32_spacing_of_positions_m": float(f32),
            "frame": "panda_link8 (flange)", "small_and_explained": bool(small),
            "explanation": "DROID computes cartesian_position as polymetis robot_model.forward_kinematics(joint_positions) "
                           "with ee_link_name panda_link8 (droid/franka/robot.py get_robot_state), in torch float32, from "
                           "the same joint reading. The residual is therefore float32 rounding plus any difference between "
                           "polymetis' Panda model and ours."}


def fit_momentum_model(eps) -> tuple[np.ndarray, np.ndarray]:
    """Exploratory alternative state update (not used by the adapter): per-joint
    dq[t] = a * dq[t-1] + b * delta(v[t-1]), dq[t] = q[t+1] - q[t], least squares on all episodes."""
    X_dq, X_cmd, Y = [], [], []
    for e in eps:
        q, v = e.joint_position, e.act_joint_velocity
        dq = np.diff(q, axis=0)
        if len(dq) >= 3:
            X_dq.append(dq[:-1]); X_cmd.append(droid_joint_velocity_to_delta(v[:-2])); Y.append(dq[1:])  # noqa: E702
    X_dq, X_cmd, Y = map(np.concatenate, (X_dq, X_cmd, Y))
    coef = np.array([np.linalg.lstsq(np.c_[X_dq[:, j], X_cmd[:, j]], Y[:, j], rcond=None)[0] for j in range(7)])
    return coef[:, 0], coef[:, 1]


def response_bias(eps, al) -> dict:
    """Systematic part of the franka_response residual. Per joint: mean and t statistic of
    q[t+2] - q[t+1] - gain * delta(v_t). Per episode: grasp-centre position of the open-loop integration
    (q_v from q[1], recorded actions, the state update of the adapter) minus the recorded one at the end."""
    chain = panda_flange_chain()
    g = al.virtual_franka["response_gain"]
    T_l8_tcp = al.T_link8_tcp
    res, drift, dur = [], [], []
    for e in eps:
        q, v = e.joint_position, e.act_joint_velocity
        if len(q) < 3:
            continue
        res.append(q[2:] - q[1:-1] - g * droid_joint_velocity_to_delta(v[:-2]))
        qv = q[1].copy()
        for t in range(1, len(q) - 1):
            qv = np.clip(qv + g * droid_joint_velocity_to_delta(v[t - 1]), PANDA_Q_LOWER, PANDA_Q_UPPER)
        drift.append((chain.fk(qv) @ T_l8_tcp)[:3, 3] - (droid_cartesian_to_T(e.cartesian_position[-1]) @ T_l8_tcp)[:3, 3])
        dur.append((len(q) - 2) / al.control_rate_hz)
    R_, drift, dur = np.concatenate(res), np.array(drift), np.array(dur)
    return {"definition": " ".join(response_bias.__doc__.split()),
            "mean_residual_mrad_per_step": (1000 * R_.mean(0)).tolist(),
            "rms_residual_mrad": (1000 * np.sqrt((R_**2).mean(0))).tolist(),
            "t_statistic": (R_.mean(0) / (R_.std(0) / np.sqrt(len(R_)))).tolist(),
            "episode_end_drift_mm": {"mean_xyz": (1000 * drift.mean(0)).tolist(), "median_xyz": (1000 * np.median(drift, 0)).tolist(),
                                     "fraction_upward_z": float((drift[:, 2] > 0).mean()),
                                     "median_z_rate_mm_per_min": float(1000 * np.median(drift[:, 2] / dur * 60)),
                                     "n_episodes": int(len(drift))}}


def virtual_franka_fidelity(eps, al, horizons=(1, 8, 16, 45)) -> dict:
    """How well the virtual Franka reproduces DROID's recorded motion from the recorded actions, independent of the
    Enlight: start q_v at the recorded joints q[t0], apply the following h recorded actions with each state update (the
    action recorded at t-1 drives t -> t+1), and compare the grasp-centre position FK(q_v) @ T_link8_gc with the
    recorded one at t0+h. Zero motion (q_v = q[t0]) is the baseline. h = 8 is the open-loop horizon."""
    chain = panda_flange_chain()
    gain = al.virtual_franka["response_gain"]
    T_l8_tcp = al.T_link8_tcp
    Q = [e.joint_position for e in eps]
    V = [e.act_joint_velocity for e in eps]
    TC = [droid_cartesian_to_T(e.cartesian_position) @ T_l8_tcp for e in eps]
    mom_a, mom_b = fit_momentum_model(eps)
    out = {"definition": " ".join(virtual_franka_fidelity.__doc__.split()),
           "momentum_model": {"a": mom_a.tolist(), "b": mom_b.tolist(), "definition": " ".join(fit_momentum_model.__doc__.split())}}
    for h in list(horizons) + ["episode"]:
        q0, vv, tgt = [], [], []
        for q, v, tc in zip(Q, V, TC):
            L = len(q)
            if h == "episode":
                starts, hh = np.array([1]) if L > 2 else np.array([], int), L - 2
            else:
                starts, hh = np.arange(1, L - h), h
            if len(starts) == 0 or hh < 1:
                continue
            q0.append(q[starts])
            vv.append(np.stack([v[starts + k - 1] for k in range(hh)], axis=1) if h != "episode" else v[None, :hh])
            tgt.append(tc[starts + hh, :3, 3])
        if h == "episode":  # different lengths: integrate per episode
            errs = {m: [] for m in ("franka_response", "target", "zero_motion")}
            for qs, va, tg in zip(q0, vv, tgt):
                for mode in ("franka_response", "target"):
                    qv = qs.copy()
                    for k in range(va.shape[1]):
                        d = droid_joint_velocity_to_delta(va[:, k])
                        qv = np.clip(qv + (gain * d if mode == "franka_response" else d), PANDA_Q_LOWER, PANDA_Q_UPPER)
                    errs[mode].append(float(np.linalg.norm((chain.fk(qv) @ T_l8_tcp)[:, :3, 3] - tg, axis=1)[0]))
                errs["zero_motion"].append(float(np.linalg.norm((chain.fk(qs) @ T_l8_tcp)[:, :3, 3] - tg, axis=1)[0]))
        else:
            qs, va, tg = np.concatenate(q0), np.concatenate(vv), np.concatenate(tgt)
            errs = {}
            for mode in ("franka_response", "target"):
                qv = qs.copy()
                for k in range(va.shape[1]):
                    d = droid_joint_velocity_to_delta(va[:, k])
                    qv = np.clip(qv + (gain * d if mode == "franka_response" else d), PANDA_Q_LOWER, PANDA_Q_UPPER)
                errs[mode] = np.linalg.norm((chain.fk(qv) @ T_l8_tcp)[:, :3, 3] - tg, axis=1)
            errs["zero_motion"] = np.linalg.norm((chain.fk(qs) @ T_l8_tcp)[:, :3, 3] - tg, axis=1)
            # exploratory momentum model, initialised with the observed previous joint step
            qv = qs.copy()
            dq = np.concatenate([q[np.arange(1, len(q) - h)] - q[np.arange(0, len(q) - h - 1)] for q in Q if len(q) - h > 1])
            for k in range(va.shape[1]):
                dq = mom_a * dq + mom_b * droid_joint_velocity_to_delta(va[:, k])
                qv = qv + dq
            errs["momentum_model_exploratory"] = np.linalg.norm((chain.fk(qv) @ T_l8_tcp)[:, :3, 3] - tg, axis=1)
        out[str(h)] = {m: {"median_mm": float(1000 * np.median(e)), "p90_mm": float(1000 * np.percentile(e, 90)),
                           "n": int(len(e))} for m, e in errs.items()}
    return out


def summarize_retarget(sim: dict, offsets: np.ndarray, E: int) -> list[dict]:
    rows = []
    for g, off in enumerate(offsets):
        sl = slice(g * E, (g + 1) * E)
        valid = sim["valid"][sl]
        ok = sim["ik_ok"][sl][valid]
        pe = sim["ik_pos_err"][sl][valid]
        rows.append({"offset": [float(x) for x in off], "reachable_fraction": float(ok.mean()),
                     "episodes_fully_reachable": float(np.mean([sim["ik_ok"][sl][e][valid[e]].all() for e in range(E)])),
                     "ik_err_mm_mean": float(1000 * pe.mean()), "ik_err_mm_p95": float(1000 * np.percentile(pe, 95)),
                     "path_err_mm_mean": float(1000 * np.mean(sim["path_err_mean"][sl])),
                     "path_err_mm_max": float(1000 * np.max(sim["path_err_max"][sl])),
                     "final_err_mm_median": float(1000 * np.median(sim["final_err_end"][sl])),
                     "init_ik_ok": float(np.mean(sim["init_ik_ok"][sl])),
                     "resyncs_per_episode": float(np.mean(sim["n_resync"][sl]))})
    return rows


def multistart_check(rec, al, offset, n_sample: int = 400, n_seeds: int = 30, seed: int = 0) -> dict:
    """Are the targets that the warm-started twin misses really out of reach? Re-solve a random sample of them
    from n_seeds random joint configurations (300 iterations each)."""
    from bridge.core.twin import enlight_chain

    sim = replay.simulate(rec, al, np.array([offset]), "absolute", log_positions=False)
    fails = np.argwhere(sim["valid"] & ~sim["ik_ok"])
    if len(fails) == 0:
        return {"n_failures": 0}
    rng = np.random.default_rng(seed)
    pick = fails[rng.choice(len(fails), size=min(n_sample, len(fails)), replace=False)]
    _, T_E_F = replay.offset_frames(np.array([offset]), rec.E)
    T = np.stack([T_E_F[e] @ rec.T_link8[e, t + 1] @ al.T_link8_tcp for e, t in pick])
    ch = enlight_chain(True)
    best_pe, best_re = np.full(len(T), np.inf), np.full(len(T), np.inf)
    for _ in range(n_seeds):
        q0 = rng.uniform(ch.lower + 0.05, ch.upper - 0.05, size=(len(T), 7))
        q0[:, [0, 2, 4, 6]] = rng.uniform(-np.pi, np.pi, size=(len(T), 4))
        _, _, pe, re = ch.ik(T, q0, max_iters=300, limit_margin=0.02)
        b = pe + 0.3 * re < best_pe + 0.3 * best_re
        best_pe[b], best_re[b] = pe[b], re[b]
    reach = (best_pe < 1e-3) & (best_re < 1e-2)
    return {"offset": [float(x) for x in offset], "n_failures": int(len(fails)), "n_sampled": int(len(T)),
            "reachable_from_random_seeds": float(reach.mean()),
            "unreachable_residual_mm_median": float(1000 * np.median(best_pe[~reach])) if (~reach).any() else None,
            "unreachable_residual_deg_median": float(np.degrees(np.median(best_re[~reach]))) if (~reach).any() else None,
            "failing_tcp_position_p5_p50_p95": np.percentile(T[:, :3, 3], [5, 50, 95], axis=0).tolist()}


def fig_onestep(os_res: dict, path: pathlib.Path) -> None:
    """Dot plot (a correlation against a threshold: no bars on a truncated axis)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.6))
    j = np.arange(1, 8)
    for vals, col, lab, dx in ((os_res["literal"]["corr"], "#f47230", "literal: delta(v_t) vs q[t+1] - q[t]", -0.12),
                               (os_res["timing_corrected"]["corr"], "#257de0", "timing-corrected (checked): vs q[t+2] - q_act[t]", 0.12)):
        ax.plot(j + dx, vals, "o", color=col, markersize=8, markeredgecolor="white", markeredgewidth=2, label=lab, zorder=3)
    ax.axhline(ONE_STEP_CORR_MIN, color="#555555", linewidth=1, linestyle="--", zorder=1)
    ax.text(0.55, ONE_STEP_CORR_MIN + 0.002, "threshold 0.9", fontsize=8, ha="left", va="bottom", color="#555555")
    ax.set_xlim(0.4, 7.6)
    ax.set_ylim(0.82, 0.97)
    ax.set_xticks(j, [f"J{k}" for k in j])
    ax.set_ylabel("per-joint correlation,\ncommanded delta vs recorded motion")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_grid(rows: list[dict], xs, zs, best: list[float], path: pathlib.Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    M = np.full((len(zs), len(xs)), np.nan)
    for r in rows:
        if abs(r["offset"][1]) < 1e-9:
            i, j = int(np.argmin(np.abs(np.array(zs) - r["offset"][2]))), int(np.argmin(np.abs(np.array(xs) - r["offset"][0])))
            M[i, j] = 100 * r["reachable_fraction"]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    im = ax.imshow(M, origin="lower", cmap="Blues", vmin=np.nanmin(M), vmax=100, aspect="auto")
    for i in range(len(zs)):
        for j in range(len(xs)):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if M[i, j] > np.nanmin(M) + 0.6 * (100 - np.nanmin(M)) else "#222222")
    ax.set_xticks(range(len(xs)), [f"{x:+.2f}" for x in xs])
    ax.set_yticks(range(len(zs)), [f"{z:+.2f}" for z in zs])
    ax.set_xlabel("Enlight base x in the Franka base frame (m, forward)")
    ax.set_ylabel("Enlight base z (m, up)")
    j, i = int(np.argmin(np.abs(np.array(xs) - best[0]))), int(np.argmin(np.abs(np.array(zs) - best[2])))
    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#f47230", linewidth=2))
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("tip targets reachable (%)")
    ax.set_title("Absolute retargeting of 100 DROID episodes (y = 0); box = best offset", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig_dir", default=str(DATA_ROOT / "eval/replay/figs"))
    ap.add_argument("--quick", action="store_true", help="10 episodes, coarse grid (smoke test)")
    ap.add_argument("--figs_only", action="store_true", help="redraw the figures from droid_replay.json")
    ap.add_argument("--fidelity_only", action="store_true", help="recompute virtual_franka_fidelity into droid_replay.json")
    a = ap.parse_args()
    out_dir = DATA_ROOT / "eval/replay"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = pathlib.Path(a.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    if a.fidelity_only:
        res = json.loads((out_dir / "droid_replay.json").read_text())
        eps, al = droid_data.all_episodes(), Alignment.load()
        res["virtual_franka_fidelity"] = virtual_franka_fidelity(eps, al)
        res["virtual_franka_fidelity"]["bias"] = response_bias(eps, al)
        (out_dir / "droid_replay.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res["virtual_franka_fidelity"]["bias"], indent=1))
        return
    if a.figs_only:
        res = json.loads((out_dir / "droid_replay.json").read_text())
        rt = res["retargeting"]
        fig_onestep(res["one_step"], fig_dir / "one_step.png")
        fig_grid(rt["grid_absolute"], rt["grid_x"], rt["grid_z"], rt["best_offset"], fig_dir / "retarget_grid.png")
        return
    eps = droid_data.all_episodes()
    if a.quick:
        eps = eps[:10]
    al = Alignment.load()
    t0 = time.time()
    res = {"episodes": [int(e.index) for e in eps], "alignment_file": "bridge/configs/alignment.yaml"}
    res["one_step"] = one_step(eps)
    res["frame_fit"] = frame_fit(eps)
    res["virtual_franka_fidelity"] = virtual_franka_fidelity(eps, al)
    res["virtual_franka_fidelity"]["bias"] = response_bias(eps, al)
    print(f"one-step and frame fit done ({time.time() - t0:.0f} s)", flush=True)

    rec = replay.load_recorded(eps)
    # Range chosen from the Enlight's reach with the TCP pointing down (multi-start IK map: horizontal 0.2-0.55 m,
    # height -0.4..+0.3 m from its base) against DROID's grasp-centre range (x 0.29-0.77, z -0.19-0.51 m).
    xs = [round(0.05 * i, 2) for i in range(0, 10)] if not a.quick else [0.1, 0.2, 0.3]
    zs = [round(-0.10 + 0.05 * i, 2) for i in range(0, 10)] if not a.quick else [0.0, 0.1, 0.2]
    grid = np.array([[x, 0.0, z] for z in zs for x in xs])
    sim = replay.simulate(rec, al, grid, "absolute", log_positions=False)
    rows = summarize_retarget(sim, grid, rec.E)
    print(f"absolute grid done ({time.time() - t0:.0f} s)", flush=True)
    best = max(rows, key=lambda r: (round(r["reachable_fraction"], 4), -r["ik_err_mm_mean"]))
    # y sweep at the best (x, z)
    ys = [-0.15, -0.10, -0.05, 0.05, 0.10, 0.15]
    ygrid = np.array([[best["offset"][0], y, best["offset"][2]] for y in ys])
    yrows = summarize_retarget(replay.simulate(rec, al, ygrid, "absolute", log_positions=False), ygrid, rec.E)
    cand = rows + yrows
    best = max(cand, key=lambda r: (round(r["reachable_fraction"], 4), -r["ik_err_mm_mean"]))
    best_off = np.array(best["offset"])
    # adapters at the best offset and its 4-neighbourhood, no lag
    neigh = np.array([best_off] + [best_off + d for d in ([0.05, 0, 0], [-0.05, 0, 0], [0, 0, 0.05], [0, 0, -0.05])])
    adapters = {}
    for name, kw in (("delta_eef", {"path": "delta_eef"}),
                     ("virtual_franka_franka_response", {"path": "virtual_franka", "state_update": "franka_response"}),
                     ("virtual_franka_target", {"path": "virtual_franka", "state_update": "target"})):
        s = replay.simulate(rec, al, neigh, log_positions=False, **kw)
        adapters[name] = summarize_retarget(s, neigh, rec.E)
        print(f"{name} done ({time.time() - t0:.0f} s)", flush=True)
    res["multistart_check"] = multistart_check(rec, al, best_off)
    res["retargeting"] = {"grid_absolute": rows, "y_sweep_absolute": yrows, "best_offset": best_off.tolist(),
                          "best_row": best, "adapters_no_lag": adapters,
                          "criterion": "max reachable fraction of tip targets (IK within Enlight soft joint limits, "
                                       "<1 mm / <0.57 deg), ties broken by mean IK residual",
                          "grid_x": xs, "grid_z": zs, "grid_y": ys}
    os_ok = res["one_step"]["timing_corrected"]["all_joints_above_0.9"]
    ff_ok = res["frame_fit"]["small_and_explained"]
    res["replay_check"] = {"one_step_corr_min_timing_corrected": res["one_step"]["timing_corrected"]["min_corr"],
                           "one_step_corr_min_literal": res["one_step"]["literal"]["min_corr"],
                           "one_step_pass": os_ok, "frame_fit_pass": ff_ok, "pass": bool(os_ok and ff_ok)}
    res["runtime_s"] = time.time() - t0
    (out_dir / ("droid_replay_quick.json" if a.quick else "droid_replay.json")).write_text(json.dumps(res, indent=1))
    fig_onestep(res["one_step"], fig_dir / "one_step.png")
    fig_grid(rows, xs, zs, best_off.tolist(), fig_dir / "retarget_grid.png")
    print(json.dumps({"replay_check": res["replay_check"], "best": best, "frame_fit": res["frame_fit"]["residual_fitted_B"]},
                     indent=1))


if __name__ == "__main__":
    main()
