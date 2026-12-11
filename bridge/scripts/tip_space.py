#!/usr/bin/env python3
"""Tip-space comparison of the models and of their adapters' own error, in one common space.

Space and reference: the position of the grasp centre in the DROID base frame at steps k = 1..8 after the
observation at t, against the recorded OBSERVED grasp-centre path (cartesian_position[t+k] @ T_link8_tcp,
alignment.yaml), plus the rotation error in degrees.

Windows: the open-loop windows of the 46 language episodes of droid_100 (the cached responses of
bridge/policies/openloop_eval.py, $DATA_ROOT/eval/openloop/<model>/none/responses.npz: every 15th t with
t + 8 <= T - 1), restricted to those every row can use: t >= 1 (persistence and the command in flight need t - 1).

Rows (the tip of each row is the grasp centre the adapter sends, before the base-frame alignment):
  zero_motion        the tip stays at the observed tip at t;
  persistence        constant tip velocity from the last observed step: p(t+k) = p(t) + k (p(t) - p(t-1)),
                     R(t+k) = R(t) (R(t-1)^T R(t))^k;
  lap_3b             the cached LAP-3B response through delta_eef (response_to_droid_targets);
  lap_oracle         LAP's own training label (chunk_actions on observed poses, as the server can return it:
                     labels.lap_server_view) through delta_eef;
  pi05_droid         the cached pi05_droid response, client post-processing (clip, open-loop horizon 8), through
                     VirtualFranka.apply with `franka_response`;
  recorded_velocity  DROID's recorded joint-velocity actions through the same update (the adapter's own error);
  openvla            only if the openvla checks on BridgeData V2 passed ($DATA_ROOT/eval/openvla_bridge/
                     openvla_bridge_eval.json): the cached openvla response (bridge/scripts/openvla_droid_infer.py:
                     exterior_image_1_left at t, bridge_orig) at its native single step only, k = 3 (0.2 s = 3 DROID
                     steps), OUTSIDE its home domain. State-type: the response stands for the pose at t+3, from the
                     observed tip at t (openvla_7b.tcp_after_action; the DROID base axes are taken as the WidowX
                     base's). Its k = 3 numbers are tabulated beside every other row's.
  Bias rows, outside the table: pi05_droid and recorded_velocity through `franka_response_bias`
  (bridge/configs/virtual_franka_bias.json).

Timing of the command-type rows (pi05_droid, recorded_velocity; docs/LABELS.md: an action computed from the
observation at t acts on the state at t+1 and shows at t+2), the same for a model row and its oracle row:
q_v(t) = q[t]; the step t -> t+1 is driven by the command recorded at t-1 (in flight when observation t was taken;
identical for a model and its oracle); chunk element j drives t+1+j -> t+2+j, so k = 2..8 use elements 0..6. Tip of
these rows: FK(q_v(t+k)) @ T_link8_tcp. LAP is state-type: chunk element k is the pose at t+k.

Metrics per row: position and rotation error per k (mean and median over windows); at k = 8 the direction cosine
between the row's predicted displacement (from the row's own tip at t) and the recorded one, and the along-track
coverage (predicted displacement projected on the recorded one, divided by its length), over windows whose recorded
tip moves >= 10 mm (metrics.MOVING_THRESHOLD_M). Paired bootstrap over episodes (10,000 resamples, 95% percentile
interval) of the difference in mean error at k = 8 and over k = 1..8.

These episodes are probably part of every model's training data (droid_100 is a subset of DROID).
Needs the open-loop responses of pi05_droid and lap_3b, the LAP training labels computed with LAP's own code
($DATA_ROOT/eval/labels/lap_labels_lapcode.npz, bridge/scripts/lap_label_parity.py) and the norm stats of the
LAP-3B checkpoint. Writes $DATA_ROOT/eval/tip_space/tip_space.json and the figure
$DATA_ROOT/eval/tip_space/figs/tip_space.png.
With --model_free, only the rows that need no model output and no checkpoint (zero_motion, persistence,
recorded_velocity, recorded_velocity_bias, and lap_labels: LAP's training labels rebuilt by
bridge/policies/labels.py, float64, without the server's normalisation, through delta_eef), on the same windows
rebuilt from droid_100 (metrics.windows); writes $DATA_ROOT/eval/tip_space/tip_space_model_free.json, no figure.
Usage: source env.sh && $DATA_ROOT/envs/bridge/bin/python bridge/scripts/tip_space.py [--model_free]
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import time

import numpy as np
from scipy.spatial.transform import Rotation

from bridge.adapters.alignment import Alignment
from bridge.adapters.delta_eef import response_to_droid_targets
from bridge.adapters.franka import droid_cartesian_to_T
from bridge.adapters.virtual_franka import ResponseBias, VirtualFranka
from bridge.policies import droid_data, labels, lap_3b, metrics, pi05_droid
from bridge.policies import openvla_7b as V

K = 8
BOOT = 10_000
SEED = 0
DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])
OUT_DIR = DATA_ROOT / "eval/tip_space"
LAP_NORM_STATS = DATA_ROOT / "checkpoints/lap/LAP-3B/assets/lap/norm_stats.json"
LAP_LABELS = DATA_ROOT / "eval/labels/lap_labels_lapcode.npz"
TRAINING_DATA_NOTE = ("droid_100 is a subset of DROID; these episodes are probably part of the training data of "
                      "lap_3b and pi05_droid, and of openvla (DROID was in its first-stage mix)")
K_OV = 3  # openvla's single 5 Hz step in 15 Hz DROID steps
OPENVLA_RESP = DATA_ROOT / "eval/tip_space/openvla_droid/responses.npz"
OPENVLA_CHECKS = DATA_ROOT / "eval/openvla_bridge/openvla_bridge_eval.json"
OPENVLA_PASS_KEY = "pass"  # top-level key of openvla_bridge_eval.json: all checks of openvla on BridgeData V2 passed
TABLE_ROWS = ("zero_motion", "persistence", "lap_3b", "lap_oracle", "pi05_droid", "recorded_velocity")
BIAS_ROWS = ("pi05_droid_bias", "recorded_velocity_bias")
MODEL_FREE_ROWS = ("zero_motion", "persistence", "lap_labels", "recorded_velocity", "recorded_velocity_bias")
LABEL = {"zero_motion": "zero motion", "persistence": "persistence (constant tip velocity)",
         "lap_3b": "lap_3b through delta_eef", "lap_oracle": "LAP oracle labels through delta_eef",
         "lap_labels": "LAP training labels of bridge/policies/labels.py (float64, no server normalisation) through delta_eef",
         "pi05_droid": "pi05_droid through virtual_franka (franka_response)",
         "recorded_velocity": "recorded joint velocities through virtual_franka (franka_response)",
         "pi05_droid_bias": "pi05_droid through virtual_franka (franka_response_bias)",
         "recorded_velocity_bias": "recorded joint velocities through virtual_franka (franka_response_bias)"}


def lap_targets(ep, t, a, chunk_steps=metrics.HORIZON):
    """Absolute DROID targets of a LAP response or label chunk ``a`` at window t, relative to the observed pose."""
    c = ep.cartesian_position
    g = float(lap_3b.lap_gripper_obs(ep.gripper_position[t])[0])
    return response_to_droid_targets({"actions": a}, c[t, :3], c[t, 3:6], g, chunk_steps=chunk_steps)


def rot_deg(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    c = (np.einsum("...ij,...ij->...", Ra, Rb) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def persistence(tips: np.ndarray, t: int) -> np.ndarray:
    """(K, 4, 4) constant-velocity extrapolation of the observed tip from t-1 and t."""
    T0, T1 = tips[t - 1], tips[t]
    dp = T1[:3, 3] - T0[:3, 3]
    w = Rotation.from_matrix(T0[:3, :3].T @ T1[:3, :3]).as_rotvec()
    out = np.tile(np.eye(4), (K, 1, 1))
    for k in range(1, K + 1):
        out[k - 1, :3, 3] = T1[:3, 3] + k * dp
        out[k - 1, :3, :3] = T1[:3, :3] @ Rotation.from_rotvec(k * w).as_matrix()
    return out


def run_vf(al: Alignment, q0: np.ndarray, first, chunk, update: str, form: str, T_l8_tcp: np.ndarray) -> np.ndarray:
    """(K, 4, 4) tips of the virtual Franka; first = command in flight (t -> t+1), chunk[j] drives t+1+j -> t+2+j."""
    vf = VirtualFranka(al, q0, state_update=update)
    out = []
    for k in range(1, K + 1):
        cmd = first if k == 1 else chunk[k - 2]
        if form == "velocity":
            vf.apply(cmd, 0.0)
        else:
            vf.apply_target(cmd, 0.0)
        out.append(vf.flange_pose() @ T_l8_tcp)
    return np.stack(out)


def cluster_boot(diff: np.ndarray, ep_ids: np.ndarray, rng: np.random.Generator) -> dict:
    """Paired bootstrap over episodes of the mean of per-window differences."""
    eps = np.unique(ep_ids)
    sums = np.array([diff[ep_ids == e].sum() for e in eps])
    cnts = np.array([(ep_ids == e).sum() for e in eps])
    idx = rng.integers(0, len(eps), size=(BOOT, len(eps)))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean_diff": float(diff.mean()), "ci95": [float(lo), float(hi)],
            "excludes_zero": bool(lo > 0 or hi < 0), "episodes": int(len(eps)), "windows": int(len(diff))}


def figure(res: dict, path: pathlib.Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink2, grid = "#666666", "#e6e6e6"
    blue, orange = "#257de0", "#f47230"  # reference palette slots 1-2 (validated all-pairs, both modes)
    style = {"zero_motion": dict(color="#191919", ls=":", lw=1.6),
             "persistence": dict(color="#9a9a9a", ls="-.", lw=1.6),
             "lap_3b": dict(color=blue, ls="-", lw=2, marker="o", ms=4),
             "lap_oracle": dict(color=blue, ls="--", lw=1.6),
             "pi05_droid": dict(color=orange, ls="-", lw=2, marker="o", ms=4),
             "recorded_velocity": dict(color=orange, ls="--", lw=1.6)}
    short = {"zero_motion": "zero motion", "persistence": "persistence", "lap_3b": "lap_3b",
             "lap_oracle": "LAP oracle labels", "pi05_droid": "pi05_droid",
             "recorded_velocity": "recorded joint velocities"}
    ks = np.arange(1, K + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for ax, key, ylab in ((axes[0], "pos_median_mm", "grasp-centre position error, median (mm)"),
                          (axes[1], "rot_median_deg", "grasp-centre rotation error, median (deg)")):
        for r in TABLE_ROWS:
            ax.plot(ks, res["rows"][r]["per_k"][key], label=short[r], **style[r])
        ov = res["rows"].get("openvla", {})
        if "k3" in ov:  # one point: openvla's single step; slot 4 (adjacent pairs validated), direct-labelled
            y = ov["k3"][key]
            ax.plot([K_OV], [y], marker="D", ms=8, color="#f2a600", mec="white", mew=1.5, ls="none",
                    label="openvla, k = 3 only (outside its home domain)", zorder=5)
            ax.annotate("openvla", xy=(K_OV, y), xytext=(0, 9), textcoords="offset points", fontsize=8,
                        color="#191919", ha="center", va="bottom", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
        ax.set_xlabel("step k after the observation (15 Hz)", color=ink2)
        ax.set_ylabel(ylab, color=ink2)
        ax.set_xticks(ks)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#c2c2c2")
        ax.tick_params(colors=ink2)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0)
        ax.annotate("LAP oracle labels: 0 at every k (exact)", xy=(K, 0), xytext=(K, ax.get_ylim()[1] * 0.04),
                    ha="right", va="bottom", fontsize=8, color=ink2)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"Tip space, droid_100 language episodes ({res['windows']} windows, {res['episodes']} episodes)\n"
                 "solid = model, dashed = its labels through the same adapter"
                 + ("; openvla: one 5 Hz step (k = 3)" if "k3" in res["rows"].get("openvla", {}) else ""),
                 fontsize=9.5, color="#191919")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def k_metrics(tips_k: np.ndarray, obs_k: np.ndarray, origin: np.ndarray, d_rec: np.ndarray, moving: np.ndarray) -> dict:
    """Errors at one step k: tips_k, obs_k (N, 4, 4); direction cosine and along-track over the moving windows."""
    pe = 1000 * np.linalg.norm(tips_k[:, :3, 3] - obs_k[:, :3, 3], axis=1)
    re = rot_deg(tips_k[:, :3, :3], obs_k[:, :3, :3])
    d_pred = tips_k[moving, :3, 3] - origin[moving]
    nd, npd = np.linalg.norm(d_rec[moving], axis=1), np.linalg.norm(d_pred, axis=1)
    cos = np.where(npd > 0, np.einsum("ij,ij->i", d_pred, d_rec[moving]) / np.maximum(npd * nd, 1e-12), np.nan)
    along = np.einsum("ij,ij->i", d_pred, d_rec[moving]) / nd**2
    return {"pos_mean_mm": float(pe.mean()), "pos_median_mm": float(np.median(pe)), "rot_mean_deg": float(re.mean()),
            "rot_median_deg": float(np.median(re)),
            "dir_cos_median": None if np.all(np.isnan(cos)) else float(np.nanmedian(cos)),
            "along_track_median": float(np.median(along)), "_pe": pe, "_re": re}


def openvla_row(E, Tt, tip_t, tip_obs, tips, origins, rows_all, with_openvla: bool = True) -> dict:
    """The openvla row at k = 3 (only if the openvla checks on BridgeData V2 passed) and the k = 3 numbers of every
    row (origins: the tip each row's displacement is measured from, as at k = 8)."""
    k = K_OV - 1
    d_rec = tip_obs[:, k, :3, 3] - tip_t[:, :3, 3]
    moving = np.linalg.norm(d_rec, axis=1) >= metrics.MOVING_THRESHOLD_M
    out = {"k3_all_rows": {"k": K_OV, "moving_windows": int(moving.sum()), "rows": {}}}
    for r in rows_all:
        x = k_metrics(tips[r][:, k], tip_obs[:, k], origins[r], d_rec, moving)
        out["k3_all_rows"]["rows"][r] = {kk: v for kk, v in x.items() if not kk.startswith("_")}
    label = "openvla (bridge_orig) at its native single step, k = 3 only: outside its home domain"
    if not with_openvla:
        out["row"] = {"label": label, "table_row": True, "not_run": "--model_free"}
        return out
    checks = json.loads(OPENVLA_CHECKS.read_text()) if OPENVLA_CHECKS.exists() else None
    if checks is None or not checks.get(OPENVLA_PASS_KEY):
        why = (f"no {OPENVLA_CHECKS.name}" if checks is None
               else f"the openvla checks on BridgeData V2 did not pass ({OPENVLA_CHECKS.name})")
        out["row"] = {"label": label, "table_row": True, "not_run": why}
        return out
    if not OPENVLA_RESP.exists():
        out["row"] = {"label": label, "table_row": True, "not_run": f"no responses ({OPENVLA_RESP})"}
        return out
    r = np.load(OPENVLA_RESP)
    assert np.array_equal(r["episode"], E) and np.array_equal(r["t"], Tt), "openvla responses: windows differ"
    tips_ov = np.stack([V.tcp_after_action(tip_t[n], r["actions"][n]) for n in range(len(E))])
    x = k_metrics(tips_ov, tip_obs[:, k], tip_t[:, :3, 3], d_rec, moving)
    out["pos_err_k3"], out["rot_err_k3"] = x["_pe"], x["_re"]
    out["k3_all_rows"]["rows"]["openvla"] = {kk: v for kk, v in x.items() if not kk.startswith("_")}
    out["row"] = {"label": label, "table_row": True, "k": K_OV,
                  "k3": {kk: v for kk, v in x.items() if not kk.startswith("_")},
                  "pos_p90_mm": float(np.percentile(x["_pe"], 90)),
                  "action_norm_mm_median": float(1000 * np.median(np.linalg.norm(r["actions"][:, :3], axis=1))),
                  "recorded_k3_displacement_mm_median": float(1000 * np.median(np.linalg.norm(d_rec, axis=1))),
                  "home_domain_note": "BridgeData V2 is openvla's home domain; DROID frames with bridge_orig statistics are not"}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_free", action="store_true",
                    help="only zero_motion, persistence, lap_labels, recorded_velocity and recorded_velocity_bias "
                         "(no model responses, no checkpoint); writes tip_space_model_free.json")
    a = ap.parse_args()
    model_free = a.model_free
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    al = Alignment.load()
    T_l8_tcp = al.T_link8_tcp
    eps = {ep.index: ep for ep in droid_data.language_episodes()}
    if model_free:
        rows_all = MODEL_FREE_ROWS
        wins = [(e, t) for e, ep in eps.items() for t in metrics.windows(ep.length, 15)]  # the open-loop windows
        E_all, T_all = np.array([w[0] for w in wins], dtype=int), np.array([w[1] for w in wins], dtype=int)
    else:
        rows_all = TABLE_ROWS + BIAS_ROWS
        resp = {m: dict(np.load(DATA_ROOT / "eval/openloop" / m / "none/responses.npz")) for m in ("pi05_droid", "lap_3b")}
        assert np.array_equal(resp["pi05_droid"]["episode"], resp["lap_3b"]["episode"])
        assert np.array_equal(resp["pi05_droid"]["t"], resp["lap_3b"]["t"])
        lapcode = np.load(LAP_LABELS)
        by_index = {int(lapcode[k]): k.split("_")[0] for k in lapcode.files if k.endswith("_index")}
        lap_chunks = {idx: lapcode[f"{key}_chunks"].astype(np.float64) for idx, key in by_index.items()}
        stats = json.loads(LAP_NORM_STATS.read_text())
        stats = stats.get("norm_stats", stats)["actions"]
        q01, q99 = np.array(stats["q01"]), np.array(stats["q99"])
        E_all, T_all = resp["pi05_droid"]["episode"].astype(int), resp["pi05_droid"]["t"].astype(int)

    keep = np.array([t >= 1 and t + K <= eps[e].length - 1 for e, t in zip(E_all, T_all)])
    sel = np.nonzero(keep)[0]
    E, Tt = E_all[sel], T_all[sel]
    N = len(sel)
    tips = {r: np.zeros((N, K, 4, 4)) for r in rows_all}
    tip_obs = np.zeros((N, K, 4, 4))
    tip_t = np.zeros((N, 4, 4))
    tip_fk0 = np.zeros((N, 4, 4))
    vf0 = VirtualFranka(al, np.zeros(7))
    lap_label_cache: dict[int, np.ndarray] = {}
    for n, (i, e, t) in enumerate(zip(sel, E, Tt)):
        ep = eps[e]
        obs = droid_cartesian_to_T(ep.cartesian_position[: t + K + 1]) @ T_l8_tcp
        tip_obs[n] = obs[t + 1: t + K + 1]
        tip_t[n] = obs[t]
        vf0.q_v = ep.joint_position[t].astype(float)
        tip_fk0[n] = vf0.flange_pose() @ T_l8_tcp
        tips["zero_motion"][n] = np.tile(obs[t], (K, 1, 1))
        tips["persistence"][n] = persistence(obs, t)
        v_rec = ep.act_joint_velocity[t:t + K]
        q0 = ep.joint_position[t]
        vf_rows = [("recorded_velocity", v_rec, "franka_response"), ("recorded_velocity_bias", v_rec, "franka_response_bias")]
        if model_free:
            if e not in lap_label_cache:
                lap_label_cache[e] = labels.lap_label_chunks(ep.cartesian_position, ep.act_gripper_position)
            tg = lap_targets(ep, t, lap_label_cache[e][t])
            tips["lap_labels"][n] = droid_cartesian_to_T(tg[:K, :6]) @ T_l8_tcp
        else:
            tg = lap_targets(ep, t, resp["lap_3b"]["actions"][i])
            tips["lap_3b"][n] = droid_cartesian_to_T(tg[:K, :6]) @ T_l8_tcp
            server, _ = labels.lap_server_view(lap_chunks[e][t][None], q01, q99)
            tg = lap_targets(ep, t, server[0])
            tips["lap_oracle"][n] = droid_cartesian_to_T(tg[:K, :6]) @ T_l8_tcp
            v_model = pi05_droid.native_chunk({"actions": resp["pi05_droid"]["actions"][i]})["joint_velocity"]
            vf_rows += [("pi05_droid", v_model, "franka_response"), ("pi05_droid_bias", v_model, "franka_response_bias")]
        for r, chunk, upd in vf_rows:
            tips[r][n] = run_vf(al, q0, ep.act_joint_velocity[t - 1], chunk, upd, "velocity", T_l8_tcp)

    d_rec = tip_obs[:, -1, :3, 3] - tip_t[:, :3, 3]
    moving = np.linalg.norm(d_rec, axis=1) >= metrics.MOVING_THRESHOLD_M
    fk_rows = {"pi05_droid", "recorded_velocity", "pi05_droid_bias", "recorded_velocity_bias"}
    res: dict = {"windows": int(N), "episodes": int(len(np.unique(E))), "moving_windows_k8": int(moving.sum()),
                 "moving_threshold_m": metrics.MOVING_THRESHOLD_M, "training_data_note": TRAINING_DATA_NOTE,
                 "window_rule": "the open-loop windows (every 15th t of the language episodes, t + 8 <= T - 1), minus t = 0",
                 "windows_dropped_t0": int((~keep).sum()),
                 "rows_computed": "model-free rows only (--model_free)" if model_free else "all rows",
                 "timing": "command-type rows: q_v(t) = q[t]; t -> t+1 by the command recorded at t-1; chunk element j "
                           "drives t+1+j -> t+2+j (k = 2..8 use elements 0..6); LAP: element k = pose at t+k",
                 "alignment": {"T_link8_tcp": T_l8_tcp.tolist(), "response_gain": np.asarray(al.virtual_franka["response_gain"], dtype=float).tolist(),
                               "bias_model": ResponseBias().model},
                 "fk_vs_observed_tip_at_t": {"pos_median_mm": float(1000 * np.median(np.linalg.norm(tip_fk0[:, :3, 3] - tip_t[:, :3, 3], axis=1))),
                                             "pos_p90_mm": float(1000 * np.percentile(np.linalg.norm(tip_fk0[:, :3, 3] - tip_t[:, :3, 3], axis=1), 90)),
                                             "rot_median_deg": float(np.median(rot_deg(tip_fk0[:, :3, :3], tip_t[:, :3, :3]))),
                                             "note": "the k = 0 offset of the FK rows (Franka FK of q[t] vs DROID's cartesian_position[t])"},
                 "rows": {}}
    pos_err, rot_err = {}, {}
    for r in rows_all:
        pe = 1000 * np.linalg.norm(tips[r][:, :, :3, 3] - tip_obs[:, :, :3, 3], axis=2)
        re = rot_deg(tips[r][:, :, :3, :3], tip_obs[:, :, :3, :3])
        pos_err[r], rot_err[r] = pe, re
        origin = tip_fk0[:, :3, 3] if r in fk_rows else tip_t[:, :3, 3]
        d_pred = tips[r][:, -1, :3, 3] - origin
        m = moving
        nd = np.linalg.norm(d_rec[m], axis=1)
        npd = np.linalg.norm(d_pred[m], axis=1)
        cos = np.where(npd > 0, np.einsum("ij,ij->i", d_pred[m], d_rec[m]) / np.maximum(npd * nd, 1e-12), np.nan)
        along = np.einsum("ij,ij->i", d_pred[m], d_rec[m]) / nd**2
        res["rows"][r] = {
            "label": LABEL[r], "table_row": r in TABLE_ROWS,
            "per_k": {"pos_mean_mm": pe.mean(0).round(2).tolist(), "pos_median_mm": np.median(pe, 0).round(2).tolist(),
                      "pos_p90_mm": np.percentile(pe, 90, axis=0).round(2).tolist(),
                      "rot_mean_deg": re.mean(0).round(3).tolist(), "rot_median_deg": np.median(re, 0).round(3).tolist()},
            "k8": {"dir_cos_mean": None if np.all(np.isnan(cos)) else float(np.nanmean(cos)),
                   "dir_cos_median": None if np.all(np.isnan(cos)) else float(np.nanmedian(cos)),
                   "along_track_median": float(np.median(along)), "along_track_mean": float(np.mean(along))},
            "mean_k1_8_mm": float(pe.mean())}
    ov = openvla_row(E, Tt, tip_t, tip_obs, tips,
                     {r: (tip_fk0 if r in fk_rows else tip_t)[:, :3, 3] for r in rows_all}, rows_all,
                     with_openvla=not model_free)
    res["rows"]["openvla"] = ov["row"]
    res["k3_all_rows"] = ov["k3_all_rows"]

    rng = np.random.default_rng(SEED)
    comps = {}
    for name, a_, b_, note in (
            ("lap_3b vs pi05_droid", "lap_3b", "pi05_droid", "table rows"),
            ("pi05_droid with vs without the bias-corrected update", "pi05_droid_bias", "pi05_droid",
             "bias row against its table row")):
        if a_ not in pos_err or b_ not in pos_err:
            continue
        comps[name] = {"a": a_, "b": b_, "note": note,
                       "k8_mm": cluster_boot(pos_err[a_][:, -1] - pos_err[b_][:, -1], E, rng),
                       "mean_k1_8_mm": cluster_boot(pos_err[a_].mean(1) - pos_err[b_].mean(1), E, rng),
                       "k8_rot_deg": cluster_boot(rot_err[a_][:, -1] - rot_err[b_][:, -1], E, rng)}
    if "pos_err_k3" in ov:
        for b_row in ("zero_motion", "pi05_droid"):
            comps[f"openvla vs {b_row} at k = 3"] = {
                "a": "openvla", "b": b_row, "note": "openvla's single step, outside its home domain",
                "k3_mm": cluster_boot(ov["pos_err_k3"] - pos_err[b_row][:, K_OV - 1], E, rng),
                "k3_rot_deg": cluster_boot(ov["rot_err_k3"] - rot_err[b_row][:, K_OV - 1], E, rng)}
    res["paired_bootstrap"] = {"resamples": BOOT, "seed": SEED, "unit": "episodes (cluster), paired windows",
                               "difference": "a - b (negative = a better)", "comparisons": comps}
    res["inputs"] = {"responses": None if model_free else
                     {m: str(DATA_ROOT / "eval/openloop" / m / "none/responses.npz") for m in resp},
                     "lap_labels": None if model_free else str(LAP_LABELS),
                     "lap_norm_stats": None if model_free else str(LAP_NORM_STATS),
                     "openvla_responses": str(OPENVLA_RESP), "openvla_checks": str(OPENVLA_CHECKS),
                     "git": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
    res["wall_s"] = round(time.time() - t_start, 1)
    out_json = OUT_DIR / ("tip_space_model_free.json" if model_free else "tip_space.json")
    out_json.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else float(o)))
    wrote = [out_json]
    if not model_free:
        (OUT_DIR / "figs").mkdir(parents=True, exist_ok=True)
        figure(res, OUT_DIR / "figs" / "tip_space.png")
        wrote.append(OUT_DIR / "figs" / "tip_space.png")

    print(f"windows {N}, episodes {res['episodes']}, moving at k=8 {int(moving.sum())}; {TRAINING_DATA_NOTE}")
    print("FK vs observed tip at t:", res["fk_vs_observed_tip_at_t"])
    print("\n| row | " + " | ".join(f"k={k}" for k in range(1, K + 1)) + " | dir cos k=8 | along-track k=8 | rot k=8 (deg) |")
    print("|---|" + "---|" * (K + 3))
    for r in rows_all:
        x = res["rows"][r]
        cells = " | ".join(f"{a:.1f} / {b:.1f}" for a, b in zip(x["per_k"]["pos_mean_mm"], x["per_k"]["pos_median_mm"]))
        dc = x["k8"]["dir_cos_median"]
        print(f"| {r} | {cells} | {'n/a' if dc is None else f'{dc:.3f}'} | {x['k8']['along_track_median']:.2f} | "
              f"{x['per_k']['rot_mean_deg'][-1]:.2f} / {x['per_k']['rot_median_deg'][-1]:.2f} |")
    print("(position: mean / median mm; direction cosine: median over moving windows; along-track: median; rotation: mean / median)")
    if "not_run" in res["rows"]["openvla"]:
        print("openvla: NOT RUN:", res["rows"]["openvla"]["not_run"])
    print(f"\nk = {K_OV} (openvla's single step; moving windows at k = {K_OV}: {res['k3_all_rows']['moving_windows']})")
    print("| row | pos mean / median (mm) | rot mean / median (deg) | dir cos median | along-track median |")
    print("|---|---|---|---|---|")
    for r, x in res["k3_all_rows"]["rows"].items():
        dc = x["dir_cos_median"]
        print(f"| {r} | {x['pos_mean_mm']:.1f} / {x['pos_median_mm']:.1f} | {x['rot_mean_deg']:.2f} / {x['rot_median_deg']:.2f} | "
              f"{'n/a' if dc is None else f'{dc:.3f}'} | {x['along_track_median']:.2f} |")
    for name, c in comps.items():
        if "k3_mm" in c:
            print(f"{name} [{c['note']}]: k=3 {c['k3_mm']['mean_diff']:+.2f} mm {np.round(c['k3_mm']['ci95'], 2).tolist()}; "
                  f"rot k=3 {c['k3_rot_deg']['mean_diff']:+.3f} deg {np.round(c['k3_rot_deg']['ci95'], 3).tolist()}")
            continue
        print(f"{name} [{c['note']}]: k=8 {c['k8_mm']['mean_diff']:+.2f} mm {np.round(c['k8_mm']['ci95'], 2).tolist()}; "
              f"mean k=1..8 {c['mean_k1_8_mm']['mean_diff']:+.2f} mm {np.round(c['mean_k1_8_mm']['ci95'], 2).tolist()}; "
              f"rot k=8 {c['k8_rot_deg']['mean_diff']:+.3f} deg {np.round(c['k8_rot_deg']['ci95'], 3).tolist()}")
    print("wrote", *wrote, f"({res['wall_s']} s)")


if __name__ == "__main__":
    main()
