#!/usr/bin/env python3
"""Oracle check of a Diffusion Policy demonstration file: execute each demonstration's own labels open-loop
through exactly the evaluation path of train_state.py (normalise -> the evaluation environments' action wrapper ->
the label's control mode), from the demonstration's own reset, and score the task's success predicate.

What it shows: the labels, executed in pd_joint_pos, are the commands that produced the episode, so the task must succeed (up
to float32 rounding of the normalisation round trip); a failure means a bug in the evaluation path.
After the demonstration ends, its last label is held until the task's step limit.
Writes $DG_LOGS/dp/oracle_<set name>.json.
Usage: source env.sh && taskset -c $DATAGEN_CPUS $DG_PY datagen/dp/oracle_replay.py \
           --demo-path $DG_DATASETS/dp/analytical_drawer/n500.h5 --n 100
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

import numpy as np


def main():
    import gymnasium as gym
    import h5py

    from datagen.dp.common import Normalizer, bowl_objects, make_env_thunk, summarize

    ap = argparse.ArgumentParser()
    ap.add_argument("--demo-path", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--num-envs", type=int, default=10)
    args = ap.parse_args()
    meta = json.loads(pathlib.Path(args.demo_path).with_suffix(".json").read_text())
    env_info, labels = meta["env_info"], meta["labels"]
    with h5py.File(args.demo_path, "r") as f:
        acts = [f[f"traj_{i}"]["actions"][()] for i in range(len(f))]
    norm = Normalizer.fit(acts)  # as train_state.py with all demonstrations of the file
    T = int(env_info["max_episode_steps"])
    env_kwargs = {k: v for k, v in env_info["env_kwargs"].items() if k != "control_mode"}
    env_kwargs.update(obs_mode="state", reward_mode="sparse", max_episode_steps=T)
    envs = gym.vector.AsyncVectorEnv([make_env_thunk(env_info["env_id"], env_kwargs, labels, norm, 1)
                                      for _ in range(args.num_envs)], context="forkserver")
    eps = meta["episodes"][: args.n]
    rows = []
    t0 = time.time()
    for k in range(0, len(eps), args.num_envs):
        batch = eps[k:k + args.num_envs]
        pad = batch + [batch[-1]] * (args.num_envs - len(batch))
        envs.reset(seed=[int(e["reset_kwargs"].get("seed", e["seed"])) for e in pad],
                   options=dict(pad[0]["reset_kwargs"].get("options") or {}))
        objs = bowl_objects(envs) if env_info["env_id"] == "EnlightPutInBowl-v1" else [None] * args.num_envs
        seqs = [norm.normalize(acts[e["index"]]) for e in pad]
        once = np.zeros(args.num_envs, dtype=bool)
        first = np.full(args.num_envs, -1)
        for t in range(T):
            a = np.stack([s[min(t, len(s) - 1)] for s in seqs])
            _, _, _, _, info = envs.step(a)
            s = np.asarray(info["success"], dtype=bool).reshape(-1)
            first = np.where(s & ~once, t + 1, first)
            once |= s
        end = np.asarray(info["success"], dtype=bool).reshape(-1)
        for i, e in enumerate(batch):
            rows.append({"index": e["index"], "seed": e["seed"], "demo_T": e["T"], "success_once": bool(once[i]),
                         "success_at_end": bool(end[i]), "first_success_step": int(first[i]), "object": objs[i]})
        print(f"{k + len(batch)}/{len(eps)}: success_once so far {np.mean([r['success_once'] for r in rows]):.3f}",
              flush=True)
    envs.close()
    s = summarize(rows)
    ok = [r for r in rows if r["success_once"]]
    s.update(demo_path=args.demo_path, labels=labels, control_mode=env_info["env_kwargs"]["control_mode"],
             first_success_minus_demo_T_median=float(np.median([r["first_success_step"] - r["demo_T"] for r in ok])) if ok else None,
             wall_s=round(time.time() - t0, 1))
    out = pathlib.Path(os.environ["DG_LOGS"]) / "dp" / f"oracle_{meta['source']['name']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(s, rows=rows), indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
