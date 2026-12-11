#!/usr/bin/env python3
"""Repeated open-loop runs of LAP-3B with the exterior and wrist images in BGR order (variant bgr) against the
unchanged inputs (variant none).

    python -m bridge.policies.lap_bgr_retest

LAP samples its chunk (flow matching), so a single call per window adds sampling noise to the paired comparison.
This combines the first open-loop run (sample 1, $DATA_ROOT/eval/openloop/lap_3b/{none,bgr}) with two more
independent runs of the same 1056 windows ($DATA_ROOT/eval/openloop_rep/lap_3b/{none,bgr}_rep{1,2},
bridge/policies/openloop_eval.py against the same server), averages each window's metrics over the 3 samples, and
computes the episode-level paired bootstrap (bgr minus none, 10 000 resamples, seed 0) for the mean of the 3 samples
and for each sample alone. The difference between two samples of the unchanged input (none, samples 2 and 3) gives
the size of the sampling noise.
Writes $DATA_ROOT/eval/openloop/lap_bgr_retest.json.
"""

from __future__ import annotations

import json
import os
import pathlib

import numpy as np

from bridge.adapters.delta_eef import response_to_droid_targets
from bridge.policies import droid_data, lap_3b, metrics

DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])
METRICS = ("endpoint_mm", "dir_cos", "rot_deg")


def _lap_targets(ep, t, a, chunk_steps=metrics.HORIZON):
    c = ep.cartesian_position
    g = float(lap_3b.lap_gripper_obs(ep.gripper_position[t])[0])
    return response_to_droid_targets({"actions": a}, c[t, :3], c[t, 3:6], g, chunk_steps=chunk_steps)


def lap_rows(resp, eps) -> list[dict]:
    """Per-window metrics of the model and the two baselines (zero, repeat_last), as bridge/policies/openloop_eval.py
    computes them, from stored LAP responses."""
    rows = []
    for e, t, a in zip(resp["episode"], resp["t"], resp["actions"]):
        ep, t = eps[int(e)], int(t)
        preds = metrics.lap_predictions(ep, t, _lap_targets(ep, t, a))
        row = {k: metrics.lap_window_metrics(ep, t, p) for k, p in preds.items()}
        rows.append(row | {"episode": int(e), "t": t})
    return rows


def _dirs(variant: str) -> list[pathlib.Path]:
    return ([DATA_ROOT / "eval/openloop/lap_3b" / variant]
            + [DATA_ROOT / "eval/openloop_rep/lap_3b" / f"{variant}_rep{r}" for r in (1, 2)])


def _rows(d: pathlib.Path, eps) -> dict[tuple[int, int], dict]:
    return {(r["episode"], r["t"]): r["model"] for r in lap_rows(np.load(d / "responses.npz"), eps)}


def main() -> None:
    eps = {e.index: e for e in droid_data.language_episodes()}
    runs = {v: [_rows(d, eps) for d in _dirs(v)] for v in ("none", "bgr")}
    keys = sorted(set.intersection(*(set(r) for v in runs for r in runs[v])))
    res = {"n_windows": len(keys), "n_samples_per_window": 3, "runs": {v: [str(d) for d in _dirs(v)] for v in runs}}
    for label, sel in (("mean_of_3_samples", slice(None)), ("sample_1", slice(0, 1)), ("sample_2", slice(1, 2)),
                       ("sample_3", slice(2, 3))):
        out = {}
        for m in METRICS:
            avg = {v: [{"episode": k[0], "t": k[1], "model": {m: float(np.nanmean([r[k][m] for r in runs[v][sel]]))}}
                       for k in keys] for v in runs}
            epm = {v: metrics.episode_means(avg[v], "model", m) for v in avg}
            b = metrics.bootstrap_diff(epm["bgr"], epm["none"])
            worse = (b["ci95"][1] < 0) if metrics.HIGHER_BETTER[m] else (b["ci95"][0] > 0)
            out[m] = {"none": float(np.mean(list(epm["none"].values()))), "bgr": float(np.mean(list(epm["bgr"].values()))),
                      "diff": b["mean_diff"], "ci95": b["ci95"], "degrades_beyond_noise": bool(worse)}
        res[label] = out
    # sampling noise for scale: the same input twice (none sample 2 minus sample 3)
    for m in METRICS:
        a = metrics.episode_means([{"episode": k[0], "model": {m: runs["none"][1][k][m]}} for k in keys], "model", m)
        c = metrics.episode_means([{"episode": k[0], "model": {m: runs["none"][2][k][m]}} for k in keys], "model", m)
        res.setdefault("none_vs_none_noise", {})[m] = metrics.bootstrap_diff(a, c)
    path = DATA_ROOT / "eval/openloop/lap_bgr_retest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("n_windows", "mean_of_3_samples", "none_vs_none_noise")}, indent=1))


if __name__ == "__main__":
    main()
