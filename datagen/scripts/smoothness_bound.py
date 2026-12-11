#!/usr/bin/env python3
"""Smoothness filter of the RL roll-outs: the bound, defined relative to the analytical data.

Metric of an episode (datagen/generators/common.py, smoothness): the 95th percentile over the episode of
|second difference| of the commanded tool position, in mm per control step^2 (a = metric * 15^2 / 1000 m/s^2).
Bound of a task = BOUND_FACTOR x the 99th percentile of the metric over the kept episodes of the analytical
generator for that task. The RL roll-outs
report their yield at 1, 1.5, 2 and 3 times that percentile as well.
Writes $DG_LOGS/ppo/smoothness_bound_<task>.json.
Usage: source env.sh && $DG_PY datagen/scripts/smoothness_bound.py --task bowl
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib

import h5py
import numpy as np

from datagen.generators.common import smoothness

BOUND_FACTOR = 2.0
MASTERS = {"bowl": "analytical/EnlightPutInBowl-v1/bowl_L2.h5", "drawer": "analytical/EnlightCloseDrawer-v1/drawer.h5",
           "bowl_L0": "analytical/EnlightPutInBowl-v1/bowl_L0.h5"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=sorted(MASTERS), required=True)
    args = ap.parse_args()
    path = pathlib.Path(os.environ["DG_TRAJ"]) / MASTERS[args.task]
    vals = []
    with h5py.File(path, "r") as f:
        for k in f:
            vals.append(smoothness(f[k]["extras/cmd_tcp_pose"][()]))
    vals = np.array(vals)
    p99 = float(np.percentile(vals, 99))
    out = {"task": args.task, "master": str(path), "n": len(vals), "metric": "p95 |d2 cmd tool position| (mm/step^2)",
           "analytical": {q: float(np.percentile(vals, q)) for q in (50, 90, 99)} | {"max": float(vals.max())},
           "bound_factor": BOUND_FACTOR, "bound": BOUND_FACTOR * p99,
           "alternatives": {str(f): f * p99 for f in (1.0, 1.5, 2.0, 3.0)}}
    o = pathlib.Path(os.environ["DG_LOGS"]) / "ppo" / f"smoothness_bound_{args.task}.json"
    o.parent.mkdir(parents=True, exist_ok=True)
    o.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
