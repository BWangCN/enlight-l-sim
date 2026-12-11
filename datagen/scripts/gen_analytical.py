#!/usr/bin/env python3
"""Run the analytical generator (datagen/generators/analytical.py) on consecutive reset seeds, CPU backend,
pd_joint_pos, and record every kept episode.

One episode per seed: reset(seed, reconfigure=True) (new object or drawer unit), solve, classify. An episode is
kept when the task's success predicate holds at its last step and every command passes the bridge's
SafetyEnvelope unclipped and every commanded and measured joint position is inside the bridge's soft limits
(datagen/generators/common.py); otherwise it gets the first failure class that applies (analytical.py). Kept
episodes are written with ManiSkill's RecordEpisode layout (env states at every step, actions = commanded joint
target + commanded pad gap) plus `extras` (commanded tool pose, phase) and per-episode metadata in the JSON
(datagen/generators/common.py, DatagenRecorder).

Writes $DG_TRAJ/analytical/<env id>/<name>.h5 + .json and $DG_LOGS/analytical/<name>.json (one row per seed and the
summary: solved fraction over all seeds and over the first --check-n seeds, failure classes, per object, yield,
episodes per hour, envelope margins).
Usage: source env.sh && taskset -c $DATAGEN_CPUS $DG_PY datagen/scripts/gen_analytical.py \
           --task bowl --level L2 --seeds 0:1300 --num-procs 8 --name bowl_L2
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import time
import traceback

import numpy as np

TASKS = {"bowl": "EnlightPutInBowl-v1", "drawer": "EnlightCloseDrawer-v1"}
GEN_RNG_SALT = 5  # generator parameters: np.random.default_rng([GEN_RNG_SALT, seed])


def make_env(args):
    import gymnasium as gym

    import mani_skill.envs  # noqa: F401

    import datagen.tasks  # noqa: F401

    kw = dict(obs_mode="none", control_mode="pd_joint_pos", sim_backend="physx_cpu", reward_mode="dense")
    if args.task == "bowl":
        kw["level"] = args.level
    return gym.make(TASKS[args.task], **kw)


def episode_meta(env, args, seed: int, commit: str) -> dict:
    from datagen import config as C

    from transforms3d.quaternions import quat2mat

    u = env.unwrapped
    tcp = u.agent.tcp_pose7_base()[0].cpu().numpy().astype(float)
    T_bt = np.eye(4)
    T_bt[:3, :3], T_bt[:3, 3] = quat2mat(tcp[3:]), tcp[:3]
    cams = {}
    for uid, prm in u.camera_params_base().items():
        c2b = prm["cam2base_cv"][0].cpu().numpy().astype(float)
        cams[uid] = {"intrinsic_cv": prm["intrinsic_cv"][0].cpu().numpy().tolist(), "cam2base_cv_at_reset": c2b.tolist()}
        if uid == "wrist":  # mounted on the gripper: constant in the tool frame
            cams[uid]["cam2tcp_cv"] = (np.linalg.inv(T_bt) @ c2b).tolist()
    meta = {"generator": "analytical", "task": TASKS[args.task], "seed": seed, "code_commit": commit,
            "control_hz": float(u.control_freq), "instruction": u.instructions()[0],
            "instruction_idx": int(u.instruction_idx[0]), "cameras": cams,
            "image_size_wh": list(C.image_size())}
    if args.task == "bowl":
        from datagen.tasks.put_in_bowl import OBJECT_NAMES

        mid = u.model_ids[0]
        meta.update(level=args.level, object_id=mid, object=OBJECT_NAMES[mid])
    else:
        meta.update(drawer_size_whd=[float(x) for x in u.unit_sizes[0]], init_opening=float(u.init_opening[0]),
                    layout_found=bool(u.layout_found[0]))
    return meta


def run_seeds(args, seeds: list[int], proc_id: int) -> tuple[str, list[dict]]:
    import torch

    torch.set_num_threads(1)
    from datagen.generators import analytical as A
    from datagen.generators.common import (DatagenRecorder, Kinematics, envelope_margins, envelope_violations,
                                           git_commit, joint_limit_violations)
    from datagen.motionplanning import task_poses as TP

    env = make_env(args)
    out_dir = pathlib.Path(os.environ["DG_TRAJ"]) / "analytical" / TASKS[args.task]
    name = args.name + (f".{proc_id}" if args.num_procs > 1 else "")
    env = DatagenRecorder(env, output_dir=str(out_dir), trajectory_name=name, source_type="analytical",
                          source_desc="datagen/generators/analytical.py")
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
        except Exception as e:  # an unexpected planner error counts as a failed plan (as upstream's run.py)
            cls, detail = A.PLAN, f"exception: {e!r} {traceback.format_exc(limit=2)}"
        success = r.success()
        row = {"seed": seed, "steps": r.steps, "success": success, "params": r.params,
               "rrt_segments": r.flags.get("rrt_segments", 0), "rrt_phases": r.flags.get("rrt_phases", [])}
        if args.task == "bowl":
            row["object"] = env.episode_meta["object"]
        if success:
            cls = None
            if r.steps:
                env_v = envelope_violations(np.array(r.meas), np.array(r.cmd_tcp), np.array(r.cmd_gap), r.dt)
                jl_t = joint_limit_violations(kin, np.array(r.q_target))
                jl_m = joint_limit_violations(kin, np.array(r.q_meas))
                row["margins"] = envelope_margins(np.array(r.meas), np.array(r.cmd_tcp))
                if env_v or jl_t or jl_m:
                    cls = A.LIMITS
                    detail = json.dumps({"envelope": env_v[:5], "n_envelope": len(env_v), "joint_target": jl_t[:5],
                                         "joint_measured": jl_m[:5]})
        elif cls is None:
            cls = A.classify_end(r, TASKS[args.task])
        row.update(cls=cls, detail=detail, kept=success and cls is None, wall_s=round(time.time() - t0, 2))
        if row["kept"]:
            env.episode_meta.update(success=True, length=r.steps, params=r.params)
        env.flush_trajectory(save=row["kept"])
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k not in ("params",)}), flush=True)
    path = env._h5_file.filename
    env.close()
    return path, rows


def summarise(args, rows: list[dict], out: str, wall: float) -> dict:
    from datagen.generators.analytical import FAILURE_CLASSES

    def stats(rr):
        n = len(rr)
        cls = {c: sum(1 for r in rr if r["cls"] == c) for c in FAILURE_CLASSES}
        kept = sum(1 for r in rr if r["kept"])
        return {"n": n, "solved": kept, "solved_fraction": kept / n if n else None, "failures_by_class": cls,
                "success_before_limit_check": sum(1 for r in rr if r["success"])}

    check_rows = [r for r in rows if r["seed"] < args.check_seed0 + args.check_n and r["seed"] >= args.check_seed0]
    kept = [r for r in rows if r["kept"]]
    s = {"task": TASKS[args.task], "level": args.level if args.task == "bowl" else None,
         "seeds": [rows[0]["seed"], rows[-1]["seed"]] if rows else None, "all": stats(rows),
         "check": dict(stats(check_rows), seeds=[args.check_seed0, args.check_seed0 + args.check_n - 1]),
         "kept": len(kept), "trajectories": out, "wall_s": round(wall, 1), "num_procs": args.num_procs,
         "kept_per_hour": len(kept) / wall * 3600 if wall else None,
         "length": {"mean": float(np.mean([r["steps"] for r in kept])) if kept else None,
                    "max": int(np.max([r["steps"] for r in kept])) if kept else None},
         "margins": {k: {"max": float(np.max([r["margins"][k] for r in kept])),
                         "p99": float(np.percentile([r["margins"][k] for r in kept], 99))}
                     for k in ("max_translation", "max_rotation")} if kept else None,
         "rrt_episodes": sum(1 for r in rows if r.get("rrt_segments")),
         "rrt_episodes_by_class": {str(c): sum(1 for r in rows if r.get("rrt_segments") and r["cls"] == c)
                                   for c in (None,) + tuple(FAILURE_CLASSES)},
         "rrt_phases": {str(ph): sum(r.get("rrt_phases", []).count(ph) for r in rows)
                        for ph in sorted({p for r in rows for p in r.get("rrt_phases", [])})}}
    if args.task == "bowl":
        objs = sorted({r["object"] for r in rows})
        s["by_object"] = {o: dict(stats([r for r in check_rows if r["object"] == o]),
                                  all=stats([r for r in rows if r["object"] == o])) for o in objs}
    s["check"]["pass_80"] = bool(s["check"]["n"] == args.check_n and s["check"]["solved_fraction"] >= 0.80)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=sorted(TASKS), required=True)
    ap.add_argument("--level", default="L2")
    ap.add_argument("--seeds", default="0:500", help="start:stop")
    ap.add_argument("--num-procs", type=int, default=8)
    ap.add_argument("--name", required=True)
    ap.add_argument("--check-seed0", type=int, default=0)
    ap.add_argument("--check-n", type=int, default=500)
    args = ap.parse_args()
    a, b = (int(x) for x in args.seeds.split(":"))
    seeds = list(range(a, b))
    t0 = time.time()
    if args.num_procs > 1:
        chunks = [seeds[i::args.num_procs] for i in range(args.num_procs)]
        with mp.get_context("spawn").Pool(args.num_procs) as pool:
            res = pool.starmap(run_seeds, [(args, c, i) for i, c in enumerate(chunks)])
        from mani_skill.trajectory.merge_trajectory import merge_trajectories

        paths = [r[0] for r in res]
        out = paths[0][: -len(".0.h5")] + ".h5"
        merge_trajectories(out, paths)
        for p in paths:
            os.remove(p)
            os.remove(p.replace(".h5", ".json"))
        rows = sorted([r for _, rr in res for r in rr], key=lambda r: r["seed"])
    else:
        out, rows = run_seeds(args, seeds, 0)
    s = summarise(args, rows, out, time.time() - t0)
    log = pathlib.Path(os.environ["DG_LOGS"]) / "analytical"
    log.mkdir(parents=True, exist_ok=True)
    (log / f"{args.name}.json").write_text(json.dumps(dict(s, rows=rows), indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
