#!/usr/bin/env python3
"""The Enlight motion-planning solver on 100 EnlightPickCube-v1 episodes (seeds 0-99).

Same protocol as ManiSkill's mani_skill/examples/motionplanning/panda/run.py: CPU backend,
pd_joint_pos, RecordEpisode (trajectories with env states, actions), one attempt per seed, an episode is
solved when the info of its last step says success; a planning failure counts as unsolved. Additionally
records, per seed, the stage at which planning failed, the episode length, and whether the episode fits in
the task's step limit.

Writes $DG_TRAJ/pick_cube_planner/EnlightPickCube-v1/motionplanning/<name>.h5/.json and
$DG_LOGS/pick_cube_planner/mp_pickcube.json.
Usage: source env.sh && taskset -c $DATAGEN_CPUS $DG_PY datagen/scripts/check_pick_cube_planner.py [-n 100] [--num-procs 4]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import time

import gymnasium as gym
import numpy as np

ENV_ID = "EnlightPickCube-v1"


def run_seeds(args, seeds: list[int], proc_id: int) -> tuple[str, list[dict]]:
    import mani_skill.envs  # noqa: F401
    import datagen.tasks  # noqa: F401
    from mani_skill.utils.wrappers.record import RecordEpisode

    from datagen.motionplanning.pick_cube import solve
    from datagen.tasks.pick_cube import MAX_EPISODE_STEPS

    env = gym.make(ENV_ID, obs_mode="none", control_mode="pd_joint_pos", render_mode="rgb_array",
                   sim_backend="physx_cpu", reward_mode="dense")
    out_dir = pathlib.Path(os.environ["DG_TRAJ"]) / "pick_cube_planner" / ENV_ID / "motionplanning"
    name = args.traj_name + (f".{proc_id}" if args.num_procs > 1 else "")
    env = RecordEpisode(env, output_dir=str(out_dir), trajectory_name=name, save_video=False,
                        source_type="motionplanning", source_desc="datagen/motionplanning/pick_cube.py (Enlight solver)",
                        record_reward=False, save_on_reset=False)
    rows = []
    for seed in seeds:
        t0 = time.time()
        try:
            res, stage = solve(env, seed=seed)
        except Exception as e:  # same as upstream: an exception is a failed plan
            res, stage = -1, f"exception: {e}"
        if res == -1:
            row = {"seed": seed, "success": False, "stage": stage, "length": None}
        else:
            info = res[-1]
            n = int(info["elapsed_steps"].item())
            row = {"seed": seed, "success": bool(info["success"].item()), "stage": stage, "length": n,
                   "within_step_limit": n <= MAX_EPISODE_STEPS,
                   "is_grasped_at_end": bool(info["is_grasped"].item()), "is_obj_placed": bool(info["is_obj_placed"].item()),
                   "is_robot_static": bool(info["is_robot_static"].item())}
        row["wall_s"] = time.time() - t0
        rows.append(row)
        env.flush_trajectory()
        print(json.dumps(row), flush=True)
    path = env._h5_file.filename
    env.close()
    return path, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", "--num-traj", type=int, default=100)
    ap.add_argument("--num-procs", type=int, default=4)
    ap.add_argument("--traj-name", default="enlight_pickcube_mp")
    args = ap.parse_args()
    seeds = list(range(args.num_traj))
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
    from datagen.tasks.pick_cube import MAX_EPISODE_STEPS

    solved = [r for r in rows if r["success"]]
    lengths = [r["length"] for r in solved]
    stages = {}
    for r in rows:
        if not r["success"]:
            stages[r["stage"]] = stages.get(r["stage"], 0) + 1
    summary = {
        "env_id": ENV_ID,
        "n": len(rows),
        "solved": len(solved),
        "failures_by_stage": stages,
        "unsolved_seeds": [r["seed"] for r in rows if not r["success"]],
        "length_mean": float(np.mean(lengths)) if lengths else None,
        "length_max": int(np.max(lengths)) if lengths else None,
        "solved_within_step_limit": sum(1 for r in solved if r["within_step_limit"]),
        "max_episode_steps": MAX_EPISODE_STEPS,
        "trajectories": out,
        "wall_s": time.time() - t0,
        "rows": rows,
        "pass": len(solved) >= 95 and len(rows) == 100,
    }
    log = pathlib.Path(os.environ["DG_LOGS"]) / "pick_cube_planner"
    log.mkdir(parents=True, exist_ok=True)
    (log / "mp_pickcube.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))
    print("pick-cube planner (>= 95 of 100 solved)", "PASS" if summary["pass"] else "FAIL")


if __name__ == "__main__":
    main()
