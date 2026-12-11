#!/usr/bin/env python3
"""Every kept episode of a dataset replays exactly and still satisfies the success predicate.

Replay = action replay: a fresh environment of the episode's task (CPU backend, the recording's control mode
and task options), reset with the recorded seed and reset options, then the recorded actions executed one by
one. Compared at every step with the recorded simulator state (all actors, articulations, controller and task
state): the maximum absolute difference over all state arrays; "exact" = 0 at every step (bit-identical float32
states; at t = 0 the invalid, stale task/prev_action of the
older recordings is not compared, see below). The success predicate is the task's own (info["success"] of the last step, which requires the
5-step hold). Episodes = the dataset's (the render cache index: the first EPISODES_PER_SET kept episodes by seed).
Writes $DG_LOGS/replay/replay_<name>.json.
Usage: source env.sh && taskset -c $DATAGEN_CPUS $DG_PY datagen/scripts/check_replay.py --name analytical_bowl_L2
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import time

import numpy as np


def flat(d: dict, p: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{p}{k}/"))
        else:
            out[f"{p}{k}"] = np.asarray(v)
    return out


def worker(master: str, jobs: list[dict]) -> list[dict]:
    import gymnasium as gym
    import h5py
    import torch

    torch.set_num_threads(1)
    import mani_skill.envs  # noqa: F401
    from mani_skill.utils import common

    import datagen.tasks  # noqa: F401
    from datagen.generators.replay import load_states

    mj = json.loads(pathlib.Path(master).with_suffix(".json").read_text())
    info = mj["env_info"]
    kw = dict(info["env_kwargs"])
    kw.update(obs_mode="none", sim_backend="physx_cpu")
    env = gym.make(info["env_id"], **kw)
    u = env.unwrapped
    eps = {e["episode_id"]: e for e in mj["episodes"]}
    rows = []
    with h5py.File(master, "r") as f:
        for job in jobs:
            t0 = time.time()
            ep = eps[job["episode_id"]]
            traj = f[f"traj_{ep['episode_id']}"]
            rec = {k: v for k, v in flat(load_states(traj)).items()}
            actions = traj["actions"][()]
            rk = ep["reset_kwargs"]
            env.reset(seed=rk.get("seed", ep["episode_seed"]), options=dict(rk.get("options") or {}))

            # a reset state can carry the previous episode's last action as task/prev_action, marked invalid
            # (task/prev_action_step = -10) and never used by the reward or the dynamics (datagen/tasks/common.py,
            # _initialize_cell, zeroes it): excluded from the comparison at t = 0 only
            stale = float(rec["task/prev_action_step"][0].reshape(-1)[0]) < 0

            def diff(t):
                s = flat(common.to_numpy(u.get_state_dict()))
                return max(float(np.abs(s[k][0].astype(np.float64) - rec[k][t].astype(np.float64)).max())
                           for k in rec if not (t == 0 and stale and k == "task/prev_action"))

            d0 = diff(0)
            dmax, first_nonzero, success = d0, (0 if d0 > 0 else None), None
            for t, a in enumerate(actions):
                _, _, _, _, inf = env.step(torch.as_tensor(a[None], dtype=torch.float32))
                d = diff(t + 1)
                if d > 0 and first_nonzero is None:
                    first_nonzero = t + 1
                dmax = max(dmax, d)
                success = bool(inf["success"][0])
            rows.append({"index": job["index"], "seed": ep["seed"], "T": len(actions), "max_abs_state_diff": dmax,
                         "initial_state_diff": d0, "first_nonzero_step": first_nonzero, "exact": dmax == 0.0,
                         "success_at_end": success, "wall_s": round(time.time() - t0, 2)})
            print(json.dumps(rows[-1]), flush=True)
    env.close()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="render cache / export name")
    ap.add_argument("--num-procs", type=int, default=6)
    args = ap.parse_args()
    idx = json.loads((pathlib.Path(os.environ["DG_DATASETS"]) / "cache" / args.name / "cache_index.json").read_text())
    jobs = idx["index"]
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.num_procs) as pool:
        rows = sorted([r for rr in pool.starmap(worker, [(idx["master"], jobs[k :: args.num_procs])
                                                          for k in range(args.num_procs)]) for r in rr],
                      key=lambda r: r["index"])
    n = len(rows)
    s = {"name": args.name, "master": idx["master"], "n": n, "exact": sum(r["exact"] for r in rows),
         "success_at_end": sum(bool(r["success_at_end"]) for r in rows),
         "max_abs_state_diff": max(r["max_abs_state_diff"] for r in rows),
         "max_initial_state_diff": max(r["initial_state_diff"] for r in rows),
         "wall_s": round(time.time() - t0, 1)}
    s["pass"] = bool(s["exact"] == n and s["success_at_end"] == n)
    out = pathlib.Path(os.environ["DG_LOGS"]) / "replay" / f"replay_{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(s, rows=rows), indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
