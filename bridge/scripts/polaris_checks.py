#!/usr/bin/env python3
"""Checks of the pi05_droid_jointpos_polaris wrapper: client parity, oracle round trip and its tip-space rows.

Client parity: bridge/tests/test_polaris.py (request = pi05_droid's, which test_policies.py checks against openpi's
    examples/droid/main.py; native_chunk; the label round trip below on synthetic data). Its pytest result is read
    from the log named by --pytest-log and copied into the JSON.
Oracle round trip (command-type, docs/LABELS.md): label = action_dict joint_position + gripper_position at
    t .. t+14 (``chunk_actions`` of openpi@215abfb src/openpi/training/droid_rlds_dataset.py, written anew as
    label_chunk below: the last action repeated past the end); the server's view of it
    (pi05_droid_jointpos_polaris.server_view_of_labels: relative joints, quantile normalisation, float32, back to
    absolute) goes through native_chunk (the client's post-processing). Check: pass if the executed joint targets
    equal the recorded command action_dict joint_position[t + j], j = 0..7, within 1e-4 rad. Windows: every t with
    t + 7 <= T - 1, all 100 droid_100 episodes. The gripper (binarised at 0.5) is computed and written, outside the
    check, as for pi05_droid.
Tip-space rows, on the windows of bridge/scripts/tip_space.py (the open-loop windows of the 46 language episodes,
    every 15th t with t + 8 <= T - 1, minus t = 0), with its timing for command-type rows (q_v(t) = q[t];
    t -> t+1 by the command recorded at t-1; chunk element j drives t+1+j -> t+2+j) and its alignment (default
    profile):
      pi05_droid_jointpos_polaris  the model's response, native_chunk, VirtualFranka.apply_target (franka_response,
                                   the absolute-target form: the arm-swap bridge path for joint-position models);
      polaris_oracle               its training label as the server returns it, through the same path;
    and, recomputed on the same windows for the paired comparisons and as a check against tip_space.json:
    zero_motion, persistence, pi05_droid, recorded_velocity. Paired bootstrap over episodes:
    polaris vs pi05_droid, polaris vs zero_motion, polaris_oracle vs recorded_velocity.

Usage (bridge env; the inference step needs the polaris server on 127.0.0.1:8004, round_trip needs no server):
  source env.sh
  $DATA_ROOT/envs/bridge/bin/python bridge/scripts/polaris_checks.py infer
  $DATA_ROOT/envs/bridge/bin/python bridge/scripts/polaris_checks.py evaluate --pytest-log $DG_LOGS/pytest_polaris.log
  $DATA_ROOT/envs/bridge/bin/python bridge/scripts/polaris_checks.py round_trip
Writes $DATA_ROOT/eval/openloop/pi05_droid_jointpos_polaris/none/responses.npz (infer),
$DATA_ROOT/eval/armswap/polaris_checks.json (evaluate) and $DATA_ROOT/eval/armswap/polaris_round_trip.json
(round_trip: the oracle round trip alone, from the checkpoint's norm stats and droid_100).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import time

import numpy as np

from bridge.adapters.alignment import Alignment
from bridge.adapters.franka import droid_cartesian_to_T
from bridge.adapters.virtual_franka import VirtualFranka
from bridge.policies import droid_data, metrics, pi05_droid
from bridge.policies import pi05_droid_jointpos_polaris as P
from bridge.scripts import tip_space as TS

DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])
RESP_DIR = DATA_ROOT / "eval/openloop" / P.NAME / "none"
OUT = DATA_ROOT / "eval/armswap/polaris_checks.json"
OUT_ROUND_TRIP = DATA_ROOT / "eval/armswap/polaris_round_trip.json"
CKPT_DIR = pathlib.Path(os.environ.get("OPENPI_DATA_HOME", DATA_ROOT / "checkpoints/openpi")) / P.CHECKPOINT_SUBDIR
JOINT_TOL = 1e-4  # rad: check of the oracle round trip (command-type joint commands)
K = TS.K
CHUNK = P.EXPECTED_CHUNK[0]


def tip_space_windows() -> tuple[np.ndarray, np.ndarray]:
    r = np.load(DATA_ROOT / "eval/openloop/pi05_droid/none/responses.npz")
    return r["episode"].astype(int), r["t"].astype(int)


def infer(host: str, port: int) -> None:
    from bridge.policies.common import PolicyClient

    RESP_DIR.mkdir(parents=True, exist_ok=True)
    eps = {ep.index: ep for ep in droid_data.language_episodes()}
    E, Tt = tip_space_windows()
    client = PolicyClient(host, port)
    acts = []
    t0 = time.time()
    for n, (e, t) in enumerate(zip(E, Tt)):
        obs = eps[e].obs(int(t), exterior="exterior_image_1_left", decoder="tf")
        resp = client.infer(P.build_request(obs))
        P.native_chunk(resp)  # shape check
        acts.append(np.asarray(resp["actions"], dtype=np.float64))
        if n % 100 == 0:
            print(f"{n}/{len(E)} windows, {time.time() - t0:.0f} s", flush=True)
    np.savez(RESP_DIR / "responses.npz", episode=E, t=Tt, actions=np.stack(acts))
    (RESP_DIR / "infer.json").write_text(json.dumps({
        "model": P.NAME, "server": f"{host}:{port}", "server_metadata": client.metadata, "windows": int(len(E)),
        "exterior_camera": "exterior_image_1_left", "latency_s_median": float(np.median(client.latencies_s)),
        "latency_s_first": float(client.latencies_s[0]), "wall_s": round(time.time() - t0, 1),
        "checkpoint": P.CHECKPOINT, "checkpoint_dir": str(CKPT_DIR)}, indent=1))
    print(f"wrote {RESP_DIR / 'responses.npz'} ({len(E)} windows)")


def label_chunk(ep, t: int) -> np.ndarray:
    """openpi's training label at t: (15, 8) [joint_position, gripper_position] commands, last action repeated."""
    idx = np.minimum(np.arange(t, t + CHUNK), ep.length - 1)
    return np.concatenate([ep.act_joint_position[idx], ep.act_gripper_position[idx, None]], axis=1)


def oracle_round_trip(norm: dict) -> dict:
    worst, n_win, grip_agree, grip_n, per_ep = 0.0, 0, 0, 0, {}
    for ep in droid_data.all_episodes():
        e_worst = 0.0
        for t in range(0, ep.length - 7):
            state8 = np.r_[ep.joint_position[t], ep.gripper_position[t]]
            view = P.server_view_of_labels(label_chunk(ep, t), state8, norm)
            ex = P.native_chunk({"actions": view})
            err = float(np.abs(ex["joint_position"] - ep.act_joint_position[t:t + 8]).max())
            e_worst = max(e_worst, err)
            grip_agree += int(np.sum(ex["gripper"] == (ep.act_gripper_position[t:t + 8] > 0.5)))
            grip_n += 8
            n_win += 1
        per_ep[ep.index] = e_worst
        worst = max(worst, e_worst)
    return {"windows": n_win, "episodes": len(per_ep), "max_abs_joint_err_rad": worst, "tolerance_rad": JOINT_TOL,
            "pass": bool(worst <= JOINT_TOL),
            "gripper_binarised_agreement_with_recorded_command_at_0.5": grip_agree / grip_n,
            "note": "the executed joint targets against the recorded command action_dict joint_position[t + j], "
                    "j = 0..7; float32 is the only loss (no clipping in openpi's quantile normalisation)"}


def evaluate(pytest_log: str | None) -> None:
    t_start = time.time()
    norm = P.load_norm_stats(CKPT_DIR)
    res: dict = {"model": P.NAME, "checkpoint": P.CHECKPOINT, "openpi_commit": "215abfb"}
    # client parity
    a = {"tests": "bridge/tests/test_polaris.py (and test_policies.py::test_pi05_request_matches_reference_client)"}
    if pytest_log and pathlib.Path(pytest_log).exists():
        txt = pathlib.Path(pytest_log).read_text()
        m = re.findall(r"(\d+) passed", txt)
        f = re.findall(r"(\d+) failed", txt)
        a |= {"log": pytest_log, "passed": int(m[-1]) if m else 0, "failed": int(f[-1]) if f else 0}
        a["pass"] = bool(m) and not f
    else:
        a["pass"] = None
    res["client_parity"] = a
    # oracle round trip
    res["oracle_round_trip"] = oracle_round_trip(norm)
    print("oracle round trip", res["oracle_round_trip"])
    # tip-space rows
    al = Alignment.load()
    T_l8_tcp = al.T_link8_tcp
    eps = {ep.index: ep for ep in droid_data.language_episodes()}
    resp = {m: dict(np.load(DATA_ROOT / "eval/openloop" / m / "none/responses.npz")) for m in ("pi05_droid", P.NAME)}
    assert np.array_equal(resp["pi05_droid"]["episode"], resp[P.NAME]["episode"])
    assert np.array_equal(resp["pi05_droid"]["t"], resp[P.NAME]["t"])
    E_all, T_all = resp["pi05_droid"]["episode"].astype(int), resp["pi05_droid"]["t"].astype(int)
    keep = np.array([t >= 1 and t + K <= eps[e].length - 1 for e, t in zip(E_all, T_all)])
    sel = np.nonzero(keep)[0]
    E, Tt = E_all[sel], T_all[sel]
    N = len(sel)
    rows = ("zero_motion", "persistence", "pi05_droid", "recorded_velocity", P.NAME, "polaris_oracle")
    fk_rows = {"pi05_droid", "recorded_velocity", P.NAME, "polaris_oracle"}
    tips = {r: np.zeros((N, K, 4, 4)) for r in rows}
    tip_obs, tip_t, tip_fk0 = np.zeros((N, K, 4, 4)), np.zeros((N, 4, 4)), np.zeros((N, 4, 4))
    vf0 = VirtualFranka(al, np.zeros(7))
    for n, (i, e, t) in enumerate(zip(sel, E, Tt)):
        ep = eps[e]
        obs = droid_cartesian_to_T(ep.cartesian_position[: t + K + 1]) @ T_l8_tcp
        tip_obs[n], tip_t[n] = obs[t + 1: t + K + 1], obs[t]
        vf0.q_v = ep.joint_position[t].astype(float)
        tip_fk0[n] = vf0.flange_pose() @ T_l8_tcp
        tips["zero_motion"][n] = np.tile(obs[t], (K, 1, 1))
        tips["persistence"][n] = TS.persistence(obs, t)
        q0 = ep.joint_position[t]
        v_model = pi05_droid.native_chunk({"actions": resp["pi05_droid"]["actions"][i]})["joint_velocity"]
        tips["pi05_droid"][n] = TS.run_vf(al, q0, ep.act_joint_velocity[t - 1], v_model, "franka_response", "velocity", T_l8_tcp)
        tips["recorded_velocity"][n] = TS.run_vf(al, q0, ep.act_joint_velocity[t - 1], ep.act_joint_velocity[t:t + K],
                                                 "franka_response", "velocity", T_l8_tcp)
        q_model = P.native_chunk({"actions": resp[P.NAME]["actions"][i]})["joint_position"]
        tips[P.NAME][n] = TS.run_vf(al, q0, ep.act_joint_position[t - 1], q_model, "franka_response", "target", T_l8_tcp)
        state8 = np.r_[ep.joint_position[t], ep.gripper_position[t]]
        q_or = P.native_chunk({"actions": P.server_view_of_labels(label_chunk(ep, t), state8, norm)})["joint_position"]
        tips["polaris_oracle"][n] = TS.run_vf(al, q0, ep.act_joint_position[t - 1], q_or, "franka_response", "target", T_l8_tcp)

    d_rec = tip_obs[:, -1, :3, 3] - tip_t[:, :3, 3]
    moving = np.linalg.norm(d_rec, axis=1) >= metrics.MOVING_THRESHOLD_M
    pos_err, rot_err, table = {}, {}, {}
    for r in rows:
        pe = 1000 * np.linalg.norm(tips[r][:, :, :3, 3] - tip_obs[:, :, :3, 3], axis=2)
        re_ = TS.rot_deg(tips[r][:, :, :3, :3], tip_obs[:, :, :3, :3])
        pos_err[r], rot_err[r] = pe, re_
        origin = tip_fk0[:, :3, 3] if r in fk_rows else tip_t[:, :3, 3]
        d_pred = tips[r][:, -1, :3, 3] - origin
        nd, npd = np.linalg.norm(d_rec[moving], axis=1), np.linalg.norm(d_pred[moving], axis=1)
        cos = np.where(npd > 0, np.einsum("ij,ij->i", d_pred[moving], d_rec[moving]) / np.maximum(npd * nd, 1e-12), np.nan)
        along = np.einsum("ij,ij->i", d_pred[moving], d_rec[moving]) / nd**2
        table[r] = {"per_k": {"pos_mean_mm": pe.mean(0).round(2).tolist(), "pos_median_mm": np.median(pe, 0).round(2).tolist(),
                              "pos_p90_mm": np.percentile(pe, 90, axis=0).round(2).tolist(),
                              "rot_mean_deg": re_.mean(0).round(3).tolist(), "rot_median_deg": np.median(re_, 0).round(3).tolist()},
                    "k8": {"dir_cos_mean": None if np.all(np.isnan(cos)) else float(np.nanmean(cos)),
                           "dir_cos_median": None if np.all(np.isnan(cos)) else float(np.nanmedian(cos)),
                           "along_track_median": float(np.median(along)), "along_track_mean": float(np.mean(along))},
                    "mean_k1_8_mm": float(pe.mean())}
    # the recomputed rows must equal those of tip_space.json (same windows, code and alignment)
    ref = json.loads((DATA_ROOT / "eval/tip_space/tip_space.json").read_text())
    check = {}
    for r in ("zero_motion", "persistence", "pi05_droid", "recorded_velocity"):
        a_ = np.asarray(table[r]["per_k"]["pos_mean_mm"])
        b_ = np.asarray(ref["rows"][r]["per_k"]["pos_mean_mm"])
        check[r] = float(np.abs(a_ - b_).max())
    rng = np.random.default_rng(TS.SEED)
    comps = {}
    for name, a_, b_ in ((f"{P.NAME} vs pi05_droid", P.NAME, "pi05_droid"),
                         (f"{P.NAME} vs zero_motion", P.NAME, "zero_motion"),
                         ("polaris_oracle vs recorded_velocity (adapters' own error)", "polaris_oracle", "recorded_velocity")):
        comps[name] = {"a": a_, "b": b_,
                       "k8_mm": TS.cluster_boot(pos_err[a_][:, -1] - pos_err[b_][:, -1], E, rng),
                       "mean_k1_8_mm": TS.cluster_boot(pos_err[a_].mean(1) - pos_err[b_].mean(1), E, rng),
                       "k8_rot_deg": TS.cluster_boot(rot_err[a_][:, -1] - rot_err[b_][:, -1], E, rng)}
    res["tip_space"] = {"windows": int(N), "episodes": int(len(np.unique(E))), "moving_windows_k8": int(moving.sum()),
                 "window_rule": ref["window_rule"], "timing": ref["timing"],
                 "alignment_profile": "default (as in tip_space.json)",
                 "training_data_note": "droid_100 is a subset of DROID; these episodes are probably part of this model's "
                                       "training data too (its mix is DROID 0.9 + a PolaRiS co-training set 0.1)",
                 "rows": table, "tip_space_rows_max_abs_diff_mm": check,
                 "paired_bootstrap": {"resamples": TS.BOOT, "seed": TS.SEED, "unit": "episodes (cluster), paired windows",
                                      "difference": "a - b (negative = a better)", "comparisons": comps}}
    res["pass"] = {"client_parity": a["pass"], "oracle_round_trip": res["oracle_round_trip"]["pass"],
                   "tip_space_rows": bool(N > 0)}
    res["inputs"] = {"responses": str(RESP_DIR / "responses.npz"), "norm_stats": str(CKPT_DIR / "assets/droid/norm_stats.json"),
                     "tip_space": str(DATA_ROOT / "eval/tip_space/tip_space.json"),
                     "git": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
    res["wall_s"] = round(time.time() - t_start, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print("rows recomputed against tip_space.json, max |diff| of the per-k mean (mm):", check)
    print(f"\ntip-space windows {N}, episodes {res['tip_space']['episodes']}, moving at k=8 {int(moving.sum())}")
    print("| row | " + " | ".join(f"k={k}" for k in range(1, K + 1)) + " | dir cos k=8 | along k=8 |")
    print("|---|" + "---|" * (K + 2))
    for r in rows:
        tr = table[r]
        print(f"| {r} | " + " | ".join(f"{x:.1f}" for x in tr["per_k"]["pos_mean_mm"]) +
              f" | {tr['k8']['dir_cos_median'] if tr['k8']['dir_cos_median'] is None else round(tr['k8']['dir_cos_median'], 3)}"
              f" | {tr['k8']['along_track_median']:.3f} |")
    for name, c in comps.items():
        print(name, "k8", c["k8_mm"]["mean_diff"], c["k8_mm"]["ci95"], "mean k1-8", c["mean_k1_8_mm"]["mean_diff"], c["mean_k1_8_mm"]["ci95"])
    print("pass", res["pass"])


def round_trip() -> None:
    """The oracle round trip alone (no model server): norm stats of the checkpoint and droid_100."""
    t_start = time.time()
    res: dict = {"model": P.NAME, "checkpoint": P.CHECKPOINT, "openpi_commit": "215abfb",
                 "oracle_round_trip": oracle_round_trip(P.load_norm_stats(CKPT_DIR)),
                 "inputs": {"norm_stats": str(CKPT_DIR / "assets/droid/norm_stats.json")}}
    res["wall_s"] = round(time.time() - t_start, 1)
    OUT_ROUND_TRIP.parent.mkdir(parents=True, exist_ok=True)
    OUT_ROUND_TRIP.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["oracle_round_trip"], indent=1))
    print("wrote", OUT_ROUND_TRIP, f"({res['wall_s']} s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("infer")
    pi.add_argument("--host", default="127.0.0.1")
    pi.add_argument("--port", type=int, default=8004)
    pe = sub.add_parser("evaluate")
    pe.add_argument("--pytest-log", default=None)
    sub.add_parser("round_trip")
    a = ap.parse_args()
    if a.cmd == "infer":
        infer(a.host, a.port)
    elif a.cmd == "round_trip":
        round_trip()
    else:
        evaluate(a.pytest_log)


if __name__ == "__main__":
    main()
