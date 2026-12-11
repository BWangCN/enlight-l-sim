#!/usr/bin/env python3
"""Closed-loop replay of recorded droid_100 episodes on the kinematic model of the Enlight with a tracking lag.
No images, no model.

    python -m bridge.scripts.closed_loop_replay [--offset X Y Z] [--fig_dir DIR] [--quick]
    python -m bridge.scripts.closed_loop_replay --paths virtual_franka virtual_franka_bias \\
        --out $DATA_ROOT/eval/response_bias/closed_loop_replay_bias.json --fig_dir $DATA_ROOT/eval/response_bias/figs
        (the virtual_franka rows together with the bias-corrected update of bridge/configs/virtual_franka_bias.json;
        --bias_file for another parameter file)

The recorded episodes run in closed loop on the state of the Enlight's kinematic model (KinematicTwin,
bridge/core/twin.py) with a first-order joint-space tracking lag tau in {0, 50, 100, 200} ms, at the best base
offset of the retargeting grid ($DATA_ROOT/eval/replay/droid_replay.json, retargeting.best_offset) or at --offset:
  * delta_eef: every 8 steps (LAP client CHUNK_STEPS) the oracle LAP chunk at the recording index of the
    current control step is converted as the lap_3b client does, relative to the twin's MEASURED tip pose,
    and sent at 15 Hz;
  * virtual_franka: every 8 steps (pi05 client open_loop_horizon) the adapter checks drift and re-synchronises
    q_v if needed; then the recorded joint-velocity actions of the following steps go through DROID's
    joint_velocity_to_delta and the state update, and FK(q_v) is sent at 15 Hz. Two state updates run by default
    ("franka_response", the default of alignment.yaml, and "target", the literal reading); with --paths also
    "franka_response_bias" (bridge/configs/virtual_franka_bias.json).
--quick: the first 10 episodes.

Episodes: those whose recorded tip path is fully reachable on the Enlight at this offset (absolute replay,
tau = 0), so tracking lag is not confounded with IK clamping (reachable_subset); the same metrics over all
episodes are in all_episodes.

Reference path: the same adapter with tau = 0, on the recording's clock. For delta_eef it follows the
recorded tip path (oracle chunks); for virtual_franka it is the open-loop integration of the recorded actions
through the virtual Franka, which drifts from the recording over an episode (the virtual Franka's fidelity,
bridge/scripts/droid_replay.py), so comparing each lag with the no-lag run separates the effect of the lag.

Metrics per lag (definitions here and in the code below):
  coverage   per chunk, ((p[t0+8] - p[t0]) . d) / |d|^2 with d = last target of the chunk - p[t0]
             (chunks with |d| >= 5 mm);
  delay      the time shift that best aligns the twin path with the reference path (ms);
  stretch    T_twin / T_ref, the times at which the twin and the reference reach 95% of the reference's arc
             length (progress = index of the nearest reference point, searched forward, at most 1 s ahead,
             monotone); a 1 s settle after the last target is included; episodes not reaching 95% are counted
             separately;
  final err  |tip - reference tip| at the end of the episode and after the 1 s settle; after the settle also
             against the recording's final tip (vs_recording);
  path err   mean |tip - reference tip| over the episode; also against the recorded tip path (vs_recording);
  re-syncs   per minute and per re-plan (virtual_franka);
  oscillation  direction reversals: steps whose displacement reverses the previous one (both > 1 mm),
             minus the same count on the reference path; IK branch jumps (> 0.5 rad in one control step);
  divergence episodes that end (after the settle) more than 50 mm from the no-lag end pose, the largest such
             error, and episodes whose error vs the reference keeps growing (last-quarter mean > 3x the
             first-quarter mean and > 20 mm).
Writes $DATA_ROOT/eval/replay/closed_loop_replay.json (closed_loop_replay_quick.json with --quick) and figures in
$DATA_ROOT/eval/replay/figs/.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

import numpy as np

from bridge.adapters import replay
from bridge.adapters.alignment import Alignment
from bridge.adapters.virtual_franka import ResponseBias
from bridge.policies import droid_data

DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])
LAGS_S = [0.0, 0.05, 0.10, 0.20]
COVER_MIN_M = 0.005
PROGRESS = 0.95
SETTLE_S = 1.0
LAG_COLORS = {0.0: "#84b9f3", 0.05: "#338ced", 0.10: "#1b64be", 0.20: "#0e3d7e"}  # blue ramp 250/400/550/700
REC_COLOR = "#7a7a7a"
PATHS = {"delta_eef": {"path": "delta_eef"},
         "virtual_franka": {"path": "virtual_franka", "state_update": "franka_response"},
         "virtual_franka_target": {"path": "virtual_franka", "state_update": "target"},
         "virtual_franka_bias": {"path": "virtual_franka", "state_update": "franka_response_bias"}}
DEFAULT_PATHS = ("delta_eef", "virtual_franka", "virtual_franka_target")  # without --paths


def chunk_coverage(sim: dict, n: int) -> np.ndarray:
    L = sim["length"][n]
    P, Tg = sim["twin_pos"][n], sim["target_pos"][n]
    out = []
    for t0 in range(0, L - 1, replay.REPLAN):
        if t0 + replay.REPLAN > L - 1:
            break
        d = Tg[t0 + replay.REPLAN - 1] - P[t0]
        nd = float(d @ d)
        if nd >= COVER_MIN_M**2:
            out.append(float((P[t0 + replay.REPLAN] - P[t0]) @ d / nd))
    return np.array(out)


def best_delay_steps(P: np.ndarray, Rr: np.ndarray, max_d: int = 45, min_d: int = -5) -> float:
    """argmin_d mean_t |P[t] - Rr[t - d]| (both of the same length, the reference held at its end), d in
    [min_d, max_d] steps, refined by a parabola through the three errors around the minimum."""
    n = len(P)
    max_d = min(max_d, n - 5)
    ds = np.arange(min_d, max_d + 1)
    errs = np.array([np.linalg.norm(P[d:] - Rr[: n - d], axis=1).mean() if d >= 0 else
                     np.linalg.norm(P[: n + d] - Rr[-d:], axis=1).mean() for d in ds])
    k = int(np.argmin(errs))
    if 0 < k < len(ds) - 1:
        a, b, c = errs[k - 1], errs[k], errs[k + 1]
        den = a - 2 * b + c
        return float(ds[k] + (0.5 * (a - c) / den if den > 0 else 0.0))
    return float(ds[k])


def progress(P: np.ndarray, Rr: np.ndarray, window: int = 15, tol_m: float = 5e-4) -> np.ndarray:
    """Monotone progress along the reference path: for each twin sample, the index of the nearest reference point
    in [previous index, previous index + window]. Among points within tol_m of the nearest, the latest is taken,
    so that progress moves through stationary stretches instead of sticking at their start."""
    out = np.zeros(len(P), dtype=int)
    k = 0
    for t in range(len(P)):
        hi = min(len(Rr), k + window + 1)
        d = np.linalg.norm(Rr[k:hi] - P[t], axis=1)
        k = k + int(np.nonzero(d <= d.min() + tol_m)[0][-1])
        out[t] = k
    return out


def _with_settle(sim: dict, n: int) -> np.ndarray:
    """Twin path on its own clock: the L recorded steps, then the settle samples."""
    L, Tmax = sim["length"][n], sim["rec_pos"].shape[1]
    return np.concatenate([sim["twin_pos"][n, :L], sim["twin_pos"][n, Tmax:]])


def episode_metrics(sim: dict, ref: dict, n: int, dt: float) -> dict:
    L = sim["length"][n]
    P, Q = _with_settle(sim, n), _with_settle(ref, n)  # twin with lag, reference = same adapter, tau = 0
    Rr = sim["rec_pos"][n, :L]
    seg = np.linalg.norm(np.diff(Q[:L], axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    m = {"coverage": chunk_coverage(sim, n), "ref_arc_m": float(arc[-1])}
    m["delay_ms"] = 1000 * dt * best_delay_steps(P, Q)
    if arc[-1] >= 0.05:
        k95 = int(np.searchsorted(arc, PROGRESS * arc[-1]))
        pr = progress(P, Q[:L])
        hit = np.nonzero(pr >= k95)[0]
        m["stretch"] = float(hit[0] / max(k95, 1)) if len(hit) else None
    else:
        m["stretch"] = "short"
    m["final_err_end_mm"] = 1000 * float(np.linalg.norm(P[L - 1] - Q[L - 1]))
    m["final_err_settled_mm"] = 1000 * float(np.linalg.norm(P[-1] - Q[-1]))
    m["final_err_settled_vs_recording_mm"] = 1000 * float(np.linalg.norm(P[-1] - Rr[-1]))
    err = np.linalg.norm(P[:L] - Q[:L], axis=1)
    q = max(L // 4, 1)
    m["path_err_mm_mean"] = 1000 * float(err.mean())
    m["path_err_vs_recording_mm_mean"] = 1000 * float(np.linalg.norm(P[:L] - Rr, axis=1).mean())
    m["err_growth"] = bool(err[-q:].mean() > 3 * max(err[:q].mean(), 1e-9) and err[-q:].mean() > 0.02)

    def reversals(X):
        d = np.diff(X, axis=0)
        big = np.linalg.norm(d, axis=1) > 0.001
        return int(np.sum((np.einsum("ij,ij->i", d[1:], d[:-1]) < 0) & big[1:] & big[:-1]))

    m["reversals_twin"], m["reversals_ref"] = reversals(P[:L]), reversals(Q[:L])
    m["joint_jump"] = bool(sim["max_joint_step"][n] > 0.5)
    m["end_off_50mm"] = bool(m["final_err_settled_mm"] > 50)
    m["n_resync"] = int(sim["n_resync"][n])
    m["n_replans"] = int(np.ceil((L - 1) / replay.REPLAN))
    m["duration_s"] = (L - 1) * dt
    return m


def summarize(ms: list[dict]) -> dict:
    cov = np.concatenate([m["coverage"] for m in ms]) if ms else np.array([])
    st = [m["stretch"] for m in ms if isinstance(m["stretch"], float)]
    n_nc = sum(m["stretch"] is None for m in ms)
    pct = lambda x, p: float(np.percentile(x, p)) if len(x) else None  # noqa: E731
    fe, fs = [m["final_err_end_mm"] for m in ms], [m["final_err_settled_mm"] for m in ms]
    dur = sum(m["duration_s"] for m in ms)
    return {
        "n_episodes": len(ms), "n_chunks": int(len(cov)),
        "coverage": {"median": pct(cov, 50), "p25": pct(cov, 25), "p75": pct(cov, 75), "mean": float(cov.mean()) if len(cov) else None},
        "delay_ms": {"median": pct([m["delay_ms"] for m in ms], 50), "p90": pct([m["delay_ms"] for m in ms], 90)},
        "stretch": {"median": pct(st, 50), "p90": pct(st, 90), "n_measured": len(st), "n_not_reaching_95pct": n_nc,
                    "n_short_episodes": sum(m["stretch"] == "short" for m in ms)},
        "final_err_end_mm": {"median": pct(fe, 50), "p90": pct(fe, 90), "max": max(fe) if fe else None},
        "final_err_settled_mm": {"median": pct(fs, 50), "p90": pct(fs, 90), "max": max(fs) if fs else None},
        "path_err_mm_mean": pct([m["path_err_mm_mean"] for m in ms], 50),
        "vs_recording": {"path_err_mm_mean_median": pct([m["path_err_vs_recording_mm_mean"] for m in ms], 50),
                         "final_err_settled_mm_median": pct([m["final_err_settled_vs_recording_mm"] for m in ms], 50),
                         "final_err_settled_mm_p90": pct([m["final_err_settled_vs_recording_mm"] for m in ms], 90)},
        "resync": {"total": int(sum(m["n_resync"] for m in ms)), "per_minute": 60 * sum(m["n_resync"] for m in ms) / max(dur, 1e-9),
                   "per_replan": sum(m["n_resync"] for m in ms) / max(sum(m["n_replans"] for m in ms), 1),
                   "episodes_with_resync": int(sum(m["n_resync"] > 0 for m in ms))},
        "oscillation": {"extra_reversals_per_minute": 60 * sum(m["reversals_twin"] - m["reversals_ref"] for m in ms) / max(dur, 1e-9),
                        "reversals_twin": int(sum(m["reversals_twin"] for m in ms)), "reversals_ref": int(sum(m["reversals_ref"] for m in ms)),
                        "episodes_with_joint_jump": int(sum(m["joint_jump"] for m in ms))},
        "divergence": {"episodes_settled_more_than_50mm_from_no_lag_end": int(sum(m["end_off_50mm"] for m in ms)),
                       "episodes_err_growth": int(sum(m["err_growth"] for m in ms)),
                       "max_settled_err_mm": max(fs_ref) if (fs_ref := [m["final_err_settled_mm"] for m in ms]) else None},
    }


def fig_coverage(res: dict, path: pathlib.Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [k for k in PATHS if k in res["reachable_subset"]]
    titles = {"delta_eef": "delta_eef (LAP client)", "virtual_franka": "virtual_franka, franka_response",
              "virtual_franka_target": "virtual_franka, target (literal)",
              "virtual_franka_bias": "virtual_franka, franka_response_bias"}
    fig, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names), 3.3), sharey=True)
    for ax, name in zip(np.atleast_1d(axes), names):
        for i, lag in enumerate(LAGS_S):
            c = res["reachable_subset"][name][str(lag)]["coverage"]
            ax.plot([i, i], [c["p25"], c["p75"]], color=LAG_COLORS[lag], linewidth=2, solid_capstyle="round")
            ax.plot(i, c["median"], "o", color=LAG_COLORS[lag], markersize=8, markeredgecolor="white", markeredgewidth=2)
            ax.text(i + 0.12, c["median"], f"{c['median']:.2f}", fontsize=8, va="center", color="#333333")
        ax.axhline(1.0, color=REC_COLOR, linewidth=1, linestyle=":")
        ax.set_xticks(range(len(LAGS_S)), [f"{int(1000 * x)}" for x in LAGS_S])
        ax.set_xlabel("tracking lag tau (ms)")
        ax.set_title(titles[name], fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
    np.atleast_1d(axes)[0].set_ylabel("fraction of each chunk's commanded\ndisplacement covered (median, IQR)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_example(sims: dict, n: int, ep_index: int, path: pathlib.Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["delta_eef", "virtual_franka"]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 5.2), sharex=True)
    for col, name in enumerate(names):
        for row, ax_i in enumerate((0, 2)):  # x and z
            ax = axes[row, col]
            sim0 = sims[name][0.0]
            L = sim0["length"][n]
            t = np.arange(L) / 15
            ax.plot(t, sim0["rec_pos"][n, :L, ax_i], color=REC_COLOR, linewidth=2, label="recording")
            for lag in LAGS_S:
                ax.plot(t, sims[name][lag]["twin_pos"][n, :L, ax_i], color=LAG_COLORS[lag], linewidth=1.4,
                        label=f"twin, tau {int(1000 * lag)} ms")
            ax.set_ylabel(f"tip {'xyz'[ax_i]} (m)")
            ax.spines[["top", "right"]].set_visible(False)
            if row == 0:
                ax.set_title({"delta_eef": "delta_eef (LAP client)", "virtual_franka": "virtual_franka (franka_response)"}[name], fontsize=9)
            if row == 1:
                ax.set_xlabel("time (s)")
    axes[0, 1].legend(frameon=False, fontsize=7, loc="best")
    fig.suptitle(f"Closed-loop replay, DROID episode {ep_index}, Enlight base frame", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offset", type=float, nargs=3, default=None,
                    help="default: retargeting.best_offset in $DATA_ROOT/eval/replay/droid_replay.json")
    ap.add_argument("--fig_dir", default=str(DATA_ROOT / "eval/replay/figs"))
    ap.add_argument("--example_episode", type=int, default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--paths", nargs="+", choices=list(PATHS), default=list(DEFAULT_PATHS))
    ap.add_argument("--out", default=None, help="default: $DATA_ROOT/eval/replay/closed_loop_replay.json (_quick with --quick)")
    ap.add_argument("--bias_file", default=None, help="franka_response_bias parameters (default bridge/configs/virtual_franka_bias.json)")
    a = ap.parse_args()
    out_dir = DATA_ROOT / "eval/replay"
    fig_dir = pathlib.Path(a.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    if a.offset is None:
        offset = json.loads((out_dir / "droid_replay.json").read_text())["retargeting"]["best_offset"]
    else:
        offset = a.offset
    al = Alignment.load()
    eps = droid_data.all_episodes()[: 10 if a.quick else None]
    rec = replay.load_recorded(eps)
    off = np.array([offset], dtype=float)
    t0 = time.time()
    base = replay.simulate(rec, al, off, "absolute", tau=0.0, log_positions=False, settle_s=0.0)
    reachable = np.array([bool(base["ik_ok"][e][base["valid"][e]].all()) for e in range(rec.E)])
    dt = 1.0 / al.control_rate_hz
    res = {"offset": list(map(float, offset)), "lags_s": LAGS_S, "replan_steps": replay.REPLAN, "control_rate_hz": al.control_rate_hz,
           "resync_check": "at every re-plan (before the chunk), thresholds from alignment.yaml",
           "episodes": [int(i) for i in rec.index], "reachable_episodes": [int(i) for i in rec.index[reachable]],
           "reachable_subset": {}, "all_episodes": {}}
    if "virtual_franka_bias" in a.paths:
        bias = ResponseBias(a.bias_file)
        res["bias"] = {"file": str(bias.path), "model": bias.model, "meets_all_criteria": bias.meets_all_criteria,
                       "fit_commit": bias.config.get("fit_commit"), "data_hash_sha256": bias.config.get("data_hash_sha256")}
    sims = {}
    for name in a.paths:
        kw = dict(PATHS[name])
        if kw.get("state_update") == "franka_response_bias":
            kw["bias"] = bias
        sims[name] = {}
        res["reachable_subset"][name], res["all_episodes"][name] = {}, {}
        ref = None
        for lag in LAGS_S:  # LAGS_S[0] == 0: the reference run
            sim = replay.simulate(rec, al, off, tau=lag, resync_every=replay.REPLAN, settle_s=SETTLE_S, **kw)
            ref = sim if ref is None else ref
            ms = [episode_metrics(sim, ref, n, dt) for n in range(rec.E)]
            res["reachable_subset"][name][str(lag)] = summarize([m for m, r in zip(ms, reachable) if r])
            res["all_episodes"][name][str(lag)] = summarize(ms)
            if name in ("delta_eef", "virtual_franka"):
                sims[name][lag] = {k: sim[k] for k in ("twin_pos", "rec_pos", "length")}
            print(f"{name} tau={lag}: coverage median {res['reachable_subset'][name][str(lag)]['coverage']['median']:.3f} "
                  f"({time.time() - t0:.0f} s)", flush=True)
    res["runtime_s"] = time.time() - t0
    out = pathlib.Path(a.out) if a.out else out_dir / ("closed_loop_replay_quick.json" if a.quick else "closed_loop_replay.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    stem = "closed_loop_replay" if tuple(a.paths) == DEFAULT_PATHS else out.stem
    fig_coverage(res, fig_dir / f"{stem}_coverage.png")
    # example: the reachable episode with the most motion, unless given (needs both delta_eef and virtual_franka)
    if {"delta_eef", "virtual_franka"} <= set(sims):
        if a.example_episode is None:
            arcs = [float(np.linalg.norm(np.diff(rec.T_link8[e, : rec.length[e], :3, 3], axis=0), axis=1).sum()) if reachable[e] else -1
                    for e in range(rec.E)]
            n_ex = int(np.argmax(arcs))
        else:
            n_ex = int(np.nonzero(rec.index == a.example_episode)[0][0])
        fig_example(sims, n_ex, int(rec.index[n_ex]), fig_dir / f"{stem}_example.png")
    print(json.dumps({k: {lag: {"coverage": v[lag]["coverage"]["median"], "delay_ms": v[lag]["delay_ms"]["median"],
                                "stretch": v[lag]["stretch"]["median"], "final_settled_mm": v[lag]["final_err_settled_mm"]["median"],
                                "resync_per_min": v[lag]["resync"]["per_minute"],
                                "settled_gt_50mm": v[lag]["divergence"]["episodes_settled_more_than_50mm_from_no_lag_end"]}
                          for lag in v} for k, v in res["reachable_subset"].items()}, indent=1))


if __name__ == "__main__":
    main()
