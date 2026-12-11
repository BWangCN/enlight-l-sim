#!/usr/bin/env python3
"""Gallery collector for X1: the drawer PPO roll-outs that built the RL drawer set, and their smoothness filter.

The episodes, by the gallery's rule for X1 (datagen/gallery/select.py), read from the original $DG_LOGS/ppo/rollout_drawer.json: the 3 lowest-seed
kept episodes and the 3 lowest-seed episodes that succeeded but were rejected by the smoothness filter. Only these six
are re-run, exactly as datagen/rl/rollout.py ran them (CPU backend, pd_ee_delta_pose_envelope, the deterministic actor
mean of runs/drawer_ppo/ckpt_76.pt, reset(seed, reconfigure=True), the episode ends at the first success or at the
step limit, the same filters and smoothness metric), with the per-step log of datagen/gallery/steplog.py added after
every step. The recorder writes into a temporary folder and saves nothing.
Each re-run is compared with its original row (steps, success, class, smoothness).

Writes $DG/gallery/data/X1.npz, X1_states.npy, X1.json.
Usage: source env.sh && cd $DG_RUNS/ppo && taskset -c $DATAGEN_CPUS $DG_PY $PROJECT_ROOT/datagen/gallery/collect_x1.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import time

import numpy as np


def pick(rows: list[dict]) -> dict[str, list[int]]:
    """The X1 rule on the original roll-out rows."""
    rows = sorted(rows, key=lambda r: r["seed"])
    kept = [r["seed"] for r in rows if r["kept"]][:3]
    smooth = [r["seed"] for r in rows if r["success"] and r["cls"] == "smoothness"][:3]
    return {"kept": kept, "smoothness_rejected": smooth}


def main():
    ap = argparse.ArgumentParser()
    ap.parse_args()
    import gymnasium as gym
    import torch

    torch.set_num_threads(1)
    import mani_skill.envs  # noqa: F401

    import datagen.tasks  # noqa: F401
    from datagen.gallery.runs import RUNS, data_dir, logs
    from datagen.gallery.steplog import StepLog, stack_episodes
    from datagen.generators.common import (DatagenRecorder, Kinematics, envelope_violations, git_commit,
                                           joint_limit_violations, robot_self_contacts, smoothness)
    from datagen.motionplanning.enlight_solver import EnlightMotionPlanningSolver
    from datagen.rl.ppo import Agent
    from datagen.rl.rollout import CONTROL_MODE, TASKS

    R = RUNS["X1"]
    r3 = json.loads((logs() / R["rollout_json"]).read_text())
    sel = pick(r3["rows"])
    r3rows = {r["seed"]: r for r in r3["rows"]}
    bound = json.loads((logs() / "ppo" / "smoothness_bound_drawer.json").read_text())["bound"]
    out = data_dir()
    tmp = out / "X1_recorder_tmp"
    env = gym.make(TASKS["drawer"], obs_mode="state", control_mode=CONTROL_MODE, sim_backend="physx_cpu",
                   reward_mode="dense")
    env = DatagenRecorder(env, output_dir=str(tmp), trajectory_name="tmp", source_type="rl",
                          source_desc="datagen/rl/rollout.py (gallery re-run, nothing saved)")
    u = env.unwrapped
    agent = Agent(u)
    agent.load_state_dict(torch.load(R["checkpoint"], map_location="cpu"))
    agent.eval()
    kin = None
    T_max = int(env.get_wrapper_attr("_max_episode_steps"))
    eps, rows, layout = [], [], None
    seeds = sel["kept"] + sel["smoothness_rejected"]
    for seed in sorted(seeds):
        obs, _ = env.reset(seed=seed, options=dict(reconfigure=True))
        if kin is None:
            kin = Kinematics(EnlightMotionPlanningSolver(env, add_cell_collision=False).planner)
        log = StepLog(u)
        log.start(u)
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
            log.record(u, info)
            q_cmd = arm._target_qpos[0].cpu().numpy().astype(float)
            gap = float(grip.get_state()["gap_command"][0])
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
        cls = None if success else "not_success"
        if success:
            ev = envelope_violations(np.array(meas), np.array(cmd_tcp), np.array(cmd_gap), 1.0 / u.control_freq)
            jl = joint_limit_violations(kin, np.array(q_t)) + joint_limit_violations(kin, np.array(q_m))
            row["smoothness"] = smoothness(np.array(cmd_tcp))
            if ev:
                cls = "envelope"
            elif jl:
                cls = "joint_limits"
            elif self_contacts:
                cls = "self_collision"
            elif row["smoothness"] > bound:
                cls = "smoothness"
        row.update(cls=cls, kept=cls is None)
        rr = r3rows[seed]
        row["original"] = {k: rr.get(k) for k in ("steps", "success", "cls", "kept", "smoothness")}
        row["equal"] = all(row.get(k) == rr.get(k) for k in ("steps", "success", "cls", "kept", "smoothness"))
        row["x1_group"] = "kept" if seed in sel["kept"] else "smoothness_rejected"
        env.flush_trajectory(save=False)
        ep = log.episode(0)
        ep["cmd_tcp"] = np.array(cmd_tcp, dtype=np.float32)
        ep["gen_cls"] = np.array("" if cls is None else cls)
        ep["gen_kept"] = np.array(bool(row["kept"]))
        eps.append(ep)
        layout = log.layout
        rows.append(row)
        print(json.dumps(row), flush=True)
    env.close()
    shutil.rmtree(tmp, ignore_errors=True)
    arr = stack_episodes(eps)
    states = arr.pop("state")
    arr["seed"] = np.array(sorted(seeds), dtype=np.int64)
    np.savez_compressed(out / "X1.npz", **arr)
    np.save(out / "X1_states.npy", states)
    res = {"run": "X1", "definition": R, "selection": sel, "smoothness_bound": bound, "layout": layout, "rows": rows,
           "git": git_commit(), "original_json": R["rollout_json"],
           "original_summary": {k: r3[k] for k in ("n", "success", "classes", "kept", "smoothness_bound")},
           "comparison": {"n": len(rows), "equal": sum(r["equal"] for r in rows)}}
    (out / "X1.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "layout")}, indent=1))


if __name__ == "__main__":
    main()
