#!/usr/bin/env python3
"""Roll out a trained PPO policy (datagen/rl/ppo.py checkpoint, deterministic: the actor mean) on the CPU
backend, one episode per reset seed, and record every episode that passes the filters, with the same recorder
and layout as the analytical generator (datagen/generators/common.py, DatagenRecorder): env states at every
step, actions (the policy's normalised action in pd_ee_delta_pose_envelope), extras per step (commanded joint
target = the controller's IK target, commanded pad gap, commanded tool pose = forward kinematics of the
commanded joint target), episode metadata in the JSON.

The CPU backend gives exact replays; the policy was trained on the GPU backend, so its success on the CPU (in this
script's output) can differ from its GPU evaluation (datagen/rl/eval_policy.py).

An episode ends at the first step at which the task's success predicate holds, or at the step limit. Filters,
in this order (the first that fails is the episode's class):
  not_success     no success within the step limit;
  envelope        a command would be clipped by the bridge's SafetyEnvelope (relative to the measured pose,
                  workspace box, gripper range; datagen/generators/common.py);
  joint_limits    a commanded or measured joint position outside the bridge's soft limits;
  self_collision  a contact between two robot links other than two gripper links, at any step;
  smoothness      the episode's smoothness (95th percentile of |second difference| of the commanded tool
                  position, mm/step^2) above the bound of --smoothness-bound (a JSON from
                  datagen/scripts/smoothness_bound.py, relative to the analytical data); skipped if not given.
Writes $DG_TRAJ/rl/<env id>/<name>.h5 + .json and $DG_LOGS/ppo/<name>.json.
Usage: source env.sh && taskset -c $DATAGEN_CPUS $DG_PY datagen/rl/rollout.py --task drawer \
           --checkpoint <ckpt> --seeds 0:1500 --num-procs 8 --name drawer [--smoothness-bound <json>]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import time

import numpy as np

TASKS = {"bowl": "EnlightPutInBowl-v1", "drawer": "EnlightCloseDrawer-v1"}
CONTROL_MODE = "pd_ee_delta_pose_envelope"
CLASSES = ("not_success", "envelope", "joint_limits", "self_collision", "smoothness")


def run_seeds(args, seeds: list[int], proc_id: int) -> tuple[str, list[dict]]:
    import gymnasium as gym
    import torch

    torch.set_num_threads(1)
    import mani_skill.envs  # noqa: F401

    import datagen.tasks  # noqa: F401
    from datagen.generators.common import (DatagenRecorder, Kinematics, envelope_margins, envelope_violations,
                                           git_commit, joint_limit_violations, robot_self_contacts, smoothness)
    from datagen.motionplanning.enlight_solver import EnlightMotionPlanningSolver
    from datagen.rl.ppo import Agent
    from datagen.scripts.gen_analytical import episode_meta

    kw = dict(obs_mode="state", control_mode=CONTROL_MODE, sim_backend="physx_cpu", reward_mode="dense")
    if args.task == "bowl":
        kw["level"] = args.level
    env = gym.make(TASKS[args.task], **kw)
    out_dir = pathlib.Path(os.environ["DG_TRAJ"]) / "rl" / TASKS[args.task]
    name = args.name + (f".{proc_id}" if args.num_procs > 1 else "")
    env = DatagenRecorder(env, output_dir=str(out_dir), trajectory_name=name, source_type="rl",
                          source_desc=f"datagen/rl/rollout.py, policy {args.checkpoint}")
    u = env.unwrapped
    agent = Agent(u)
    agent.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    agent.eval()
    bound = json.loads(pathlib.Path(args.smoothness_bound).read_text())["bound"] if args.smoothness_bound else None
    commit = git_commit()
    kin = None
    T_max = int(env.get_wrapper_attr("_max_episode_steps"))
    rows = []
    for seed in seeds:
        t0 = time.time()
        obs, _ = env.reset(seed=seed, options=dict(reconfigure=True))
        if kin is None:
            kin = Kinematics(EnlightMotionPlanningSolver(env, add_cell_collision=False).planner)
        args_like = argparse.Namespace(task=args.task, level=args.level)
        meta = episode_meta(env, args_like, seed, commit)
        meta["generator"] = "rl"
        meta["policy_checkpoint"] = args.checkpoint
        env.episode_meta = meta
        arm = u.agent.controller.controllers["arm"]
        grip = u.agent.controller.controllers["gripper"]
        meas, cmd_tcp, cmd_gap, q_t, q_m = [], [], [], [], []
        self_contacts, success, steps = [], False, 0
        while steps < T_max:
            meas.append(u.agent.tcp_pose7_base()[0].cpu().numpy().astype(float))
            q_m.append(u.agent.arm_qpos[0].cpu().numpy().astype(float))
            with torch.no_grad():
                action = agent.get_action(obs, deterministic=True)
            obs, _, _, _, info = env.step(action)
            q_cmd = arm._target_qpos[0].cpu().numpy().astype(float)
            gap = float(grip.get_state()["gap_command"][0])  # the commanded pad gap (m), before the ramp
            tcp = kin.tcp_base(q_cmd)
            env.add_step_extras(cmd_joint_target=q_cmd.astype(np.float32), cmd_gap=np.float32(gap),
                                cmd_tcp_pose=tcp.astype(np.float32))
            cmd_tcp.append(tcp)
            cmd_gap.append(gap)
            q_t.append(q_cmd)
            self_contacts += robot_self_contacts(env)
            steps += 1
            if bool(info["success"][0]):
                success = True
                break
        row = {"seed": seed, "steps": steps, "success": success}
        if args.task == "bowl":
            row["object"] = meta["object"]
        cls = None if success else "not_success"
        if success:
            ev = envelope_violations(np.array(meas), np.array(cmd_tcp), np.array(cmd_gap), 1.0 / u.control_freq)
            jl = joint_limit_violations(kin, np.array(q_t)) + joint_limit_violations(kin, np.array(q_m))
            row["margins"] = envelope_margins(np.array(meas), np.array(cmd_tcp))
            row["smoothness"] = smoothness(np.array(cmd_tcp))
            row["self_contacts"] = sorted({f"{a}|{b}" for a, b in self_contacts})
            if ev:
                cls, row["detail"] = "envelope", json.dumps(ev[:5])
            elif jl:
                cls, row["detail"] = "joint_limits", json.dumps(jl[:5])
            elif self_contacts:
                cls = "self_collision"
            elif bound is not None and row["smoothness"] > bound:
                cls = "smoothness"
        row.update(cls=cls, kept=cls is None, wall_s=round(time.time() - t0, 2))
        if row["kept"]:
            env.episode_meta.update(success=True, length=steps, smoothness=row["smoothness"])
        env.flush_trajectory(save=row["kept"])
        rows.append(row)
        print(json.dumps(row), flush=True)
    path = env._h5_file.filename
    env.close()
    return path, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=sorted(TASKS), required=True)
    ap.add_argument("--level", default="L0")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--seeds", default="0:100")
    ap.add_argument("--num-procs", type=int, default=8)
    ap.add_argument("--name", required=True)
    ap.add_argument("--smoothness-bound", default=None)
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
    n = len(rows)
    yield_after = {}
    left = n
    for c in CLASSES:
        left -= sum(1 for r in rows if r["cls"] == c)
        yield_after[c] = left
    kept = [r for r in rows if r["kept"]]
    s = {"task": TASKS[args.task], "level": args.level if args.task == "bowl" else None, "checkpoint": args.checkpoint,
         "n": n, "success": sum(r["success"] for r in rows), "success_fraction_cpu": sum(r["success"] for r in rows) / n,
         "classes": {c: sum(1 for r in rows if r["cls"] == c) for c in CLASSES},
         "remaining_after_filter": yield_after, "kept": len(kept), "trajectories": out,
         "smoothness_bound": args.smoothness_bound, "wall_s": round(time.time() - t0, 1),
         "kept_per_hour": len(kept) / (time.time() - t0) * 3600,
         "length_mean": float(np.mean([r["steps"] for r in kept])) if kept else None,
         "smoothness_of_successes": {q: float(np.percentile([r["smoothness"] for r in rows if r["success"]], q))
                                     for q in (50, 90, 99)} if any(r["success"] for r in rows) else None}
    log = pathlib.Path(os.environ["DG_LOGS"]) / "ppo"
    log.mkdir(parents=True, exist_ok=True)
    (log / f"rollout_{args.name}.json").write_text(json.dumps(dict(s, rows=rows), indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
