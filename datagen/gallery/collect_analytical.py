#!/usr/bin/env python3
"""Gallery collector for M1-M3: the analytical generator on seeds 0-499, repeated exactly as the original run ran it
(datagen/scripts/gen_analytical.py, run_seeds: one CPU environment per process in pd_joint_pos, reset(seed,
reconfigure=True), the Runner and the task's solver with np.random.default_rng([GEN_RNG_SALT, seed]), the same
classification and keep rule), with the per-step log of datagen/gallery/wrapper.py under the generator's recorder.
The original run used seeds 0-1299 with --num-procs P, process i taking seeds[i::P]; here process i takes the seeds
below 500 of that same sequence, so every process sees its episodes in the original order. The recorder writes into a temporary
folder under $DG/gallery/ and no trajectory is saved (flush_trajectory(save=False)); it changes nothing in the
simulation.

Writes $DG/gallery/data/<run>.npz, <run>_states.npy and <run>.json (with the generator's row per seed and the per-seed
comparison with the original $DG_LOGS/analytical/<name>.json: class, kept, success, steps).
Usage: source env.sh && taskset -c $DATAGEN_CPUS $DG_PY datagen/gallery/collect_analytical.py --run M1
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import shutil
import time
import traceback

import numpy as np


def run_seeds(run: str, seeds: list[int], proc_id: int, ep_dir: str) -> list[dict]:
    import torch

    torch.set_num_threads(1)
    from datagen.gallery.runs import RUNS
    from datagen.gallery.wrapper import StepLogWrapper
    from datagen.generators import analytical as A
    from datagen.generators.common import (DatagenRecorder, Kinematics, envelope_margins, envelope_violations,
                                           git_commit, joint_limit_violations)
    from datagen.motionplanning import task_poses as TP
    from datagen.scripts.gen_analytical import GEN_RNG_SALT, TASKS, episode_meta, make_env

    R = RUNS[run]
    args = argparse.Namespace(task=R["task"], level=R["level"] or "L2")
    logw = StepLogWrapper(make_env(args))
    tmp = pathlib.Path(ep_dir) / "recorder_tmp"
    env = DatagenRecorder(logw, output_dir=str(tmp), trajectory_name=f"tmp.{proc_id}", source_type="analytical",
                          source_desc="datagen/generators/analytical.py (gallery re-run, nothing saved)")
    commit = git_commit()
    solve = A.SOLVERS[TASKS[args.task]]
    chk = kin = None
    rows = []
    for seed in seeds:
        t0 = time.time()
        env.reset(seed=seed, options=dict(reconfigure=True))
        if chk is None:
            chk = TP.IKChecker(env)
            kin = Kinematics(chk.planner)
        env.episode_meta = episode_meta(env, args, seed, commit)
        r = A.Runner(env, chk, kin)
        cls, detail = None, ""
        try:
            solve(r, np.random.default_rng([GEN_RNG_SALT, seed]))
        except A.EpisodeEnd as e:
            cls, detail = e.cls, e.detail
        except Exception as e:  # noqa: BLE001  (as gen_analytical.py)
            cls, detail = A.PLAN, f"exception: {e!r} {traceback.format_exc(limit=2)}"
        success = r.success()
        row = {"seed": seed, "steps": r.steps, "success": success}
        if args.task == "bowl":
            row["object"] = env.episode_meta["object"]
        if success:
            cls = None
            if r.steps:
                env_v = envelope_violations(np.array(r.meas), np.array(r.cmd_tcp), np.array(r.cmd_gap), r.dt)
                jl_t = joint_limit_violations(kin, np.array(r.q_target))
                jl_m = joint_limit_violations(kin, np.array(r.q_meas))
                if env_v or jl_t or jl_m:
                    cls = A.LIMITS
        elif cls is None:
            cls = A.classify_end(r, TASKS[args.task])
        row.update(cls=cls, kept=success and cls is None, wall_s=round(time.time() - t0, 2))
        ep = logw.finish()
        ep["gen_cls"] = np.array("" if cls is None else cls)
        ep["gen_kept"] = np.array(bool(row["kept"]))
        np.savez(pathlib.Path(ep_dir) / f"ep_{seed}.npz", **ep)
        env.flush_trajectory(save=False)
        rows.append(row)
        print(json.dumps(row), flush=True)
    env.close()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, choices=["M1", "M2", "M3"])
    ap.add_argument("--seeds", default="0:500")
    args = ap.parse_args()
    from datagen.gallery.runs import RUNS, data_dir, logs
    from datagen.gallery.steplog import stack_episodes
    from datagen.generators.common import git_commit

    R = RUNS[args.run]
    a, b = (int(x) for x in args.seeds.split(":"))
    seeds = list(range(a, b))
    P = R["num_procs"]
    out = data_dir()
    ep_dir = out / f"{args.run}_eps"
    if ep_dir.exists():
        shutil.rmtree(ep_dir)
    ep_dir.mkdir(parents=True)
    t0 = time.time()
    chunks = [seeds[i::P] for i in range(P)]
    with mp.get_context("spawn").Pool(P) as pool:
        res = pool.starmap(run_seeds, [(args.run, c, i, str(ep_dir)) for i, c in enumerate(chunks)])
    rows = sorted([r for rr in res for r in rr], key=lambda r: r["seed"])
    eps = []
    for s in seeds:
        with np.load(ep_dir / f"ep_{s}.npz") as z:
            eps.append({k: z[k] for k in z.files})
    layout = json.loads(str(eps[0]["layout_json"]))
    for e in eps:
        assert json.loads(str(e.pop("layout_json"))) == layout
    arr = stack_episodes(eps)
    states = arr.pop("state")
    arr["seed"] = np.array(seeds, dtype=np.int64)
    np.savez_compressed(out / f"{args.run}.npz", **arr)
    np.save(out / f"{args.run}_states.npy", states)
    r3 = json.loads((logs() / "analytical" / f"{R['log_name']}.json").read_text())
    r3rows = {r["seed"]: r for r in r3["rows"]}
    cmp = {"n": len(rows), "equal": 0, "mismatch": []}
    for r in rows:
        rr = r3rows[r["seed"]]
        same = all(r[k] == rr[k] for k in ("cls", "kept", "success", "steps"))
        cmp["equal"] += same
        if not same:
            cmp["mismatch"].append({"seed": r["seed"], "now": {k: r[k] for k in ("cls", "kept", "success", "steps")},
                                    "original": {k: rr[k] for k in ("cls", "kept", "success", "steps")}})
    res = {"run": args.run, "definition": R, "seeds": [a, b - 1], "num_procs": P, "layout": layout, "rows": rows,
           "wall_s": round(time.time() - t0, 1), "git": git_commit(), "original_json": f"analytical/{R['log_name']}.json",
           "comparison": cmp}
    (out / f"{args.run}.json").write_text(json.dumps(res, indent=1))
    shutil.rmtree(ep_dir)
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "layout")}, indent=1))


if __name__ == "__main__":
    main()
