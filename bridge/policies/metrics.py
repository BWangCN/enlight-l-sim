"""Metrics, baselines and the episode bootstrap of the open-loop evaluation (bridge/policies/openloop_eval.py).

Windows: every 15th timestep t of every DROID episode with a language instruction, keeping only windows
with 8 recorded steps after t (t + 8 <= T - 1), so both models are scored on identical windows.

pi05_droid, native joint-velocity space (k = 0..7 are the executed steps of the chunk):
  pred v_k = clip(actions[k, :7], -1, 1) (as executed by the reference client); rec v_k = action_dict
  joint_velocity[t + k];  cos = cosine of the flattened 8x7 chunks (0 if a norm is 0);  mae = mean |pred - rec|;
  grip_acc = mean_k [(actions[k, 7] > 0.5) == (action_dict gripper_position[t + k] > 0.5)].
lap_3b, DROID Cartesian space (panda_link8 frame): the response is converted with the upstream logic to
  absolute targets x_k for times t+1..t+8; with p = position, d_hat = x_7 - p_t, d = p_{t+8} - p_t:
  dir_cos = cos(d_hat, d) and disp_ratio = |d_hat| / |d| on moving windows (|d| >= 1 cm);
  endpoint_mm = |x_7 - p_{t+8}| and rot_deg = angle(R(x_7), R_{t+8}) on all windows;
  grip_acc = mean_k [gripper_k == (action_dict gripper_position[t + k] > 0.5)].
Baselines on the same windows:
  zero        - no motion (joint velocity 0 / pose held), gripper kept at its current observed state;
  repeat_last - the last recorded action repeated: action_dict joint_velocity[t-1] (pi05), or the last
                recorded end-effector step (p_t - p_{t-1}, R_{t-1}^T R_t) applied 8 times (lap);
                gripper = action_dict gripper_position[t-1]. At t = 0 there is no last action -> zero.
Bootstrap: per-episode means, paired model-minus-baseline differences, 10 000 resamples of episodes with
replacement, 95% percentile interval. "Beats" = the whole interval on the better side of 0.
Check on the primary metrics (PRIMARY_METRICS): pass if pi05_droid beats both baselines on cos and mae, and lap_3b
on endpoint_mm, dir_cos and rot_deg. Gripper accuracy and the displacement ratio are computed and written, outside
the check.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

HORIZON = 8
MOVING_THRESHOLD_M = 0.01

HIGHER_BETTER = {"cos": True, "mae": False, "grip_acc": True, "dir_cos": True, "endpoint_mm": False,
                 "rot_deg": False, "disp_ratio": None, "grip_acc_transition": True}
PRIMARY_METRICS = {"pi05_droid": ("cos", "mae"), "lap_3b": ("endpoint_mm", "dir_cos", "rot_deg")}


def windows(T: int, stride: int = 15, horizon: int = HORIZON) -> list[int]:
    return [t for t in range(0, T, stride) if t + horizon <= T - 1]


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a.ravel() @ b.ravel() / (na * nb)) if na > 1e-9 and nb > 1e-9 else 0.0


# ----------------------------------------------------------------------------- pi05 (joint velocity)
def pi05_predictions(ep, t: int, raw_actions: np.ndarray | None) -> dict:
    """Returns {method: (v (8,7), gripper (8,) bool)} for model (if raw given) and the two baselines."""
    out = {}
    if raw_actions is not None:
        a = np.asarray(raw_actions)[:HORIZON]
        out["model"] = (np.clip(a[:, :7], -1, 1), a[:, 7] > 0.5)
    g_now = ep.gripper_position[t] > 0.5
    out["zero"] = (np.zeros((HORIZON, 7)), np.full(HORIZON, g_now))
    if t >= 1:
        out["repeat_last"] = (np.tile(np.clip(ep.act_joint_velocity[t - 1], -1, 1), (HORIZON, 1)),
                              np.full(HORIZON, ep.act_gripper_position[t - 1] > 0.5))
    else:
        out["repeat_last"] = out["zero"]
    return out


def pi05_window_metrics(ep, t: int, pred) -> dict:
    v_hat, g_hat = pred
    v = ep.act_joint_velocity[t : t + HORIZON]
    g = ep.act_gripper_position[t : t + HORIZON] > 0.5
    m = {"cos": _cos(v_hat, v), "mae": float(np.abs(v_hat - v).mean()), "grip_acc": float((g_hat == g).mean())}
    transition = bool(np.any(g != (ep.gripper_position[t] > 0.5)))
    m["grip_acc_transition"] = m["grip_acc"] if transition else np.nan
    return m


# ----------------------------------------------------------------------------- LAP (Cartesian)
def lap_predictions(ep, t: int, targets: np.ndarray | None) -> dict:
    """targets: (8, 7) absolute [xyz, euler, gripper] from the upstream conversion."""
    out = {}
    if targets is not None:
        tg = np.asarray(targets)
        out["model"] = (tg[:, :3], R.from_euler("xyz", tg[:, 3:6]).as_matrix(), tg[:, 6] > 0.5)
    p_t = ep.cartesian_position[t, :3]
    R_t = R.from_euler("xyz", ep.cartesian_position[t, 3:6])
    g_now = ep.gripper_position[t] > 0.5
    out["zero"] = (np.tile(p_t, (HORIZON, 1)), np.tile(R_t.as_matrix(), (HORIZON, 1, 1)), np.full(HORIZON, g_now))
    if t >= 1:
        dp = p_t - ep.cartesian_position[t - 1, :3]
        R_prev = R.from_euler("xyz", ep.cartesian_position[t - 1, 3:6])
        step = R_prev.inv() * R_t  # body-frame step, as LAP's euler_diff labels
        ks = np.arange(1, HORIZON + 1)
        pos = p_t[None] + ks[:, None] * dp[None]
        rots = np.stack([(R_t * R.from_rotvec(step.as_rotvec() * k)).as_matrix() for k in ks])
        out["repeat_last"] = (pos, rots, np.full(HORIZON, ep.act_gripper_position[t - 1] > 0.5))
    else:
        out["repeat_last"] = out["zero"]
    return out


def lap_window_metrics(ep, t: int, pred) -> dict:
    pos, rots, g_hat = pred
    p_t = ep.cartesian_position[t, :3]
    p_end = ep.cartesian_position[t + HORIZON, :3]
    R_end = R.from_euler("xyz", ep.cartesian_position[t + HORIZON, 3:6]).as_matrix()
    d_hat, d = pos[-1] - p_t, p_end - p_t
    moving = np.linalg.norm(d) >= MOVING_THRESHOLD_M
    Rrel = rots[-1].T @ R_end
    ang = float(np.degrees(np.arccos(np.clip((np.trace(Rrel) - 1) / 2, -1, 1))))
    g = ep.act_gripper_position[t : t + HORIZON] > 0.5
    m = {
        "endpoint_mm": float(1000 * np.linalg.norm(pos[-1] - p_end)),
        "rot_deg": ang,
        "dir_cos": _cos(d_hat, d) if moving else np.nan,
        "disp_ratio": float(np.linalg.norm(d_hat) / np.linalg.norm(d)) if moving else np.nan,
        "grip_acc": float((g_hat == g).mean()),
    }
    transition = bool(np.any(g != (ep.gripper_position[t] > 0.5)))
    m["grip_acc_transition"] = m["grip_acc"] if transition else np.nan
    return m


# ----------------------------------------------------------------------------- bootstrap
def episode_means(rows: list[dict], method: str, metric: str) -> dict[int, float]:
    by_ep: dict[int, list[float]] = {}
    for r in rows:
        v = r[method][metric]
        if not np.isnan(v):
            by_ep.setdefault(r["episode"], []).append(v)
    return {e: float(np.mean(v)) for e, v in by_ep.items()}


def bootstrap_diff(model: dict[int, float], base: dict[int, float], n: int = 10_000, seed: int = 0) -> dict:
    eps = sorted(set(model) & set(base))
    diff = np.array([model[e] - base[e] for e in eps])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(eps), size=(n, len(eps)))
    boots = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n_episodes": len(eps), "mean_diff": float(diff.mean()), "ci95": [float(lo), float(hi)]}


def summarize(rows: list[dict], metrics: list[str], methods=("model", "zero", "repeat_last")) -> dict:
    res = {}
    for m in metrics:
        entry = {}
        for meth in methods:
            vals = np.array([r[meth][m] for r in rows], dtype=float)
            vals = vals[~np.isnan(vals)]
            epm = episode_means(rows, meth, m)
            entry[meth] = {"window_mean": float(vals.mean()) if len(vals) else float("nan"),
                           "window_median": float(np.median(vals)) if len(vals) else float("nan"),
                           "n_windows": int(len(vals)),
                           "episode_mean": float(np.mean(list(epm.values()))) if epm else float("nan"),
                           "n_episodes": len(epm)}
        hb = HIGHER_BETTER.get(m)
        for base in methods[1:]:
            b = bootstrap_diff(episode_means(rows, "model", m), episode_means(rows, base, m))
            if hb is None:
                b["beats"] = None
            else:
                b["beats"] = bool(b["ci95"][0] > 0) if hb else bool(b["ci95"][1] < 0)
            entry[f"vs_{base}"] = b
        res[m] = entry
    return res
