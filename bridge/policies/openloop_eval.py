#!/usr/bin/env python3
"""Open-loop evaluation on the models' own data (droid_100, a sample of DROID), against the upstream policy server.

    python -m bridge.policies.openloop_eval --model pi05_droid --port 8001
    python -m bridge.policies.openloop_eval --model lap_3b --port 8002
    python -m bridge.policies.openloop_eval --model lap_3b --port 8002 --variant wrist_flip   # one corrupted input
    python -m bridge.policies.openloop_eval --model lap_3b --baselines_only                   # no server

Writes $DATA_ROOT/eval/openloop/<model>/<variant>/{responses.npz, windows.csv, results.json}.
With --baselines_only: no server and no camera frames; only the two baselines (zero, repeat_last) on the same
windows, the same numbers as their columns in results.json; writes $DATA_ROOT/eval/openloop/<model>/baselines.json.
Windows, metrics, baselines, bootstrap and the check on the primary metrics: bridge/policies/metrics.py.
Needs a policy server (bridge/policies/servers/) and the TF-decoded frames of droid_100
(bridge/scripts/decode_eval_frames.py).

Variants (``none`` is the reference-client wrapper; each other variant changes one step of the input pipeline):
bgr, wrist_flip (rotate the wrist image 180 deg relative to the reference client), swap_cams, ext2 (exterior
camera 2 instead of 1; both were used in training), wrong_prompt (instruction of another episode), state_units
(pi05: joint positions in degrees; lap: positions in millimetres).
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import pathlib
import time

import numpy as np

from bridge.policies import droid_data, lap_3b, metrics, pi05_droid
from bridge.policies.common import DroidObs, PolicyClient

VARIANTS = ("none", "bgr", "wrist_flip", "swap_cams", "ext2", "wrong_prompt", "state_units")


def perturb(obs: DroidObs, variant: str, model: str, other_prompt: str) -> DroidObs:
    o = dataclasses.replace(obs)
    if variant == "bgr":
        o.exterior_rgb, o.wrist_rgb = o.exterior_rgb[..., ::-1], o.wrist_rgb[..., ::-1]
    elif variant == "wrist_flip":
        o.wrist_rgb = o.wrist_rgb[::-1, ::-1]
    elif variant == "swap_cams":
        o.exterior_rgb, o.wrist_rgb = o.wrist_rgb, o.exterior_rgb
    elif variant == "wrong_prompt":
        o.prompt = other_prompt
    elif variant == "state_units":
        if model == "pi05_droid":
            o.joint_position = np.degrees(o.joint_position)
        else:
            c = o.cartesian_position.copy()
            c[:3] *= 1000.0
            o.cartesian_position = c
    return o


def baselines(model: str, eps, stride: int, path: pathlib.Path) -> dict:
    """The two baselines (zero, repeat_last) on the windows of the evaluation, without a server or camera frames:
    per metric, the same window and episode means as the baseline entries of ``metrics.summarize``."""
    t_start = time.time()
    rows = []
    for ep in eps:
        for t in metrics.windows(ep.length, stride):
            if model == "pi05_droid":
                row = {k: metrics.pi05_window_metrics(ep, t, p) for k, p in metrics.pi05_predictions(ep, t, None).items()}
            else:
                row = {k: metrics.lap_window_metrics(ep, t, p) for k, p in metrics.lap_predictions(ep, t, None).items()}
            rows.append(row | {"episode": ep.index, "t": t})
    summary = {}
    for m in rows[0]["zero"]:
        summary[m] = {}
        for meth in ("zero", "repeat_last"):
            vals = np.array([r[meth][m] for r in rows], dtype=float)
            vals = vals[~np.isnan(vals)]
            epm = metrics.episode_means(rows, meth, m)
            summary[m][meth] = {"window_mean": float(vals.mean()) if len(vals) else float("nan"),
                                "window_median": float(np.median(vals)) if len(vals) else float("nan"),
                                "n_windows": int(len(vals)),
                                "episode_mean": float(np.mean(list(epm.values()))) if epm else float("nan"),
                                "n_episodes": len(epm)}
    res = {"model": model, "n_episodes": len(eps), "n_windows": len(rows), "stride": stride,
           "episodes": [e.index for e in eps], "summary": summary, "wall_time_s": time.time() - t_start}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    for m, e in summary.items():
        print(f"{m:20s} zero {e['zero']['episode_mean']:.4f} repeat {e['repeat_last']['episode_mean']:.4f}")
    print(f"{len(rows)} windows of {len(eps)} episodes; wrote {path}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("pi05_droid", "lap_3b"), required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=None, help="the policy server (required unless --baselines_only)")
    ap.add_argument("--variant", choices=VARIANTS, default="none")
    ap.add_argument("--stride", type=int, default=15)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max_episodes", type=int, default=None)
    ap.add_argument("--baselines_only", action="store_true", help="no server: only the zero and repeat_last baselines")
    a = ap.parse_args()
    if a.port is None and not a.baselines_only:
        ap.error("--port is required unless --baselines_only")

    data_root = pathlib.Path(os.environ["DATA_ROOT"])
    if a.baselines_only:
        baselines(a.model, droid_data.language_episodes()[: a.max_episodes], a.stride,
                  pathlib.Path(a.out) if a.out else data_root / "eval/openloop" / a.model / "baselines.json")
        return
    out = pathlib.Path(a.out or data_root / "eval/openloop" / a.model / a.variant)
    out.mkdir(parents=True, exist_ok=True)
    eps = droid_data.language_episodes()[: a.max_episodes]
    client = PolicyClient(a.host, a.port)
    wrapper = pi05_droid if a.model == "pi05_droid" else lap_3b
    exterior = "exterior_image_2_left" if a.variant == "ext2" else "exterior_image_1_left"

    rows, raw_store = [], {"episode": [], "t": [], "actions": []}
    t_start = time.time()
    for i, ep in enumerate(eps):
        other_prompt = eps[(i + len(eps) // 2) % len(eps)].prompt
        for t in metrics.windows(ep.length, a.stride):
            obs = ep.obs(t, exterior=exterior, decoder="tf")
            obs_p = perturb(obs, a.variant, a.model, other_prompt)
            req = wrapper.build_request(obs_p)
            resp = client.infer(req)
            raw = np.asarray(resp["actions"], dtype=np.float64)
            raw_store["episode"].append(ep.index)
            raw_store["t"].append(t)
            raw_store["actions"].append(raw)
            if a.model == "pi05_droid":
                pi05_droid.native_chunk(resp)  # shape check
                preds = metrics.pi05_predictions(ep, t, raw)
                row = {k: metrics.pi05_window_metrics(ep, t, p) for k, p in preds.items()}
            else:
                # the conversion uses the *unperturbed* robot state as the reference pose (what the robot is at)
                targets = lap_3b.native_chunk(resp, obs if a.variant == "state_units" else obs_p)["targets"]
                preds = metrics.lap_predictions(ep, t, targets)
                row = {k: metrics.lap_window_metrics(ep, t, p) for k, p in preds.items()}
            row |= {"episode": ep.index, "t": t}
            rows.append(row)
        print(f"[{a.model}/{a.variant}] episode {ep.index} done ({i + 1}/{len(eps)}), {len(rows)} windows, "
              f"{time.time() - t_start:.0f} s", flush=True)

    np.savez(out / "responses.npz", episode=np.array(raw_store["episode"]), t=np.array(raw_store["t"]),
             actions=np.stack(raw_store["actions"]))
    metric_names = list(rows[0]["model"].keys())
    with (out / "windows.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "t"] + [f"{m}:{k}" for m in ("model", "zero", "repeat_last") for k in metric_names])
        for r in rows:
            w.writerow([r["episode"], r["t"]] + [r[m][k] for m in ("model", "zero", "repeat_last") for k in metric_names])
    summary = metrics.summarize(rows, metric_names)
    beats = {m: all(summary[m][f"vs_{b}"]["beats"] for b in ("zero", "repeat_last")) for m in metrics.PRIMARY_METRICS[a.model]}
    res = {
        "model": a.model,
        "variant": a.variant,
        "exterior_camera": exterior,
        "server": f"{a.host}:{a.port}",
        "server_metadata": client.metadata,
        "n_episodes": len(eps),
        "n_windows": len(rows),
        "episodes": [e.index for e in eps],
        "latency_s_median": float(np.median(client.latencies_s)),
        "summary": summary,
        "beats_both_baselines": beats,
        "beats_both_baselines_on_all": bool(all(beats.values())),
        "wall_time_s": time.time() - t_start,
    }
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"beats_both_baselines": beats, "beats_both_baselines_on_all": res["beats_both_baselines_on_all"]},
                     indent=1))
    for m, e in summary.items():
        print(f"{m:20s} model {e['model']['episode_mean']:.4f} zero {e['zero']['episode_mean']:.4f} "
              f"repeat {e['repeat_last']['episode_mean']:.4f} | vs zero {e['vs_zero']['ci95']} "
              f"vs repeat {e['vs_repeat_last']['ci95']}")


if __name__ == "__main__":
    main()
