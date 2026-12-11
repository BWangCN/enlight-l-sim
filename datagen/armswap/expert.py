"""Expert episodes in the arm-swap cell: the analytical generator (datagen/generators/analytical.py, unchanged) on
the Enlight in the table_pad cell (ArmSwapPutInBowl-v1 / ArmSwapCloseDrawer-v1, robot="enlight"), pd_joint_pos with
the contact-force limit on (enlight_fl.py).

    python -m datagen.armswap.expert --task bowl --seeds 40000000:40000100 --num-procs 4 --name expert_bowl --save-first 20

Used for
  - the generator check: the generator succeeds on at least 95 of 100 seeds per task with the limit on. Seeds
    40000000-40000099, so that EXPERT_SEEDS (40000000-40000019) are the first 20 of them. "Succeeds" = "kept" as
    datagen/scripts/gen_analytical.py counts it: the task's success predicate at the last step, no command that this
    cell's SafetyEnvelope (bridge/configs/safety_table_pad.yaml) clips, and every commanded and measured joint
    position inside the bridge's soft limits. The success predicate alone is reported too.
  - the 20 expert episodes per task of swap_views.py and open_loop.py: the episodes of the first --save-first seeds are recorded
    whatever their outcome (simulator and controller state at every step, ManiSkill's RecordEpisode layout, plus the
    extras commanded tool pose, phase, largest contact force of the step and whether the force limit acted).
Writes $DG_TRAJ/armswap_expert/<env id>/<name>.h5 + .json and $DATA_ROOT/eval/armswap/expert_<name>.json.
Adaptations to this cell (each explained where it is defined; the generator's code is not changed): the env and its 450-step
limit, the cell's envelope and pad (task_poses.py and the planner read them from datagen.config, which tasks.py switches
to the table_pad cell); the line-path IK keeps J3 at its start value (CellKinematics); the bowl approach hovers above
tall objects (ExpertRunner.move); the drawer push uses the nearer of its two equivalent tool yaws (solve_drawer_cell).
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
import sapien

TASKS = {"bowl": "ArmSwapPutInBowl-v1", "drawer": "ArmSwapCloseDrawer-v1"}
V1_IDS = {"bowl": "EnlightPutInBowl-v1", "drawer": "EnlightCloseDrawer-v1"}  # keys of the generator's solver tables
GEN_RNG_SALT = 5  # as gen_analytical.py: generator parameters from np.random.default_rng([5, seed])
DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])


def make_env(task: str):
    import gymnasium as gym

    import datagen.armswap.tasks  # noqa: F401

    return gym.make(TASKS[task], robot="enlight", obs_mode="none", control_mode="pd_joint_pos", sim_backend="physx_cpu",
                    reward_mode="dense")


J3_WEIGHT = 0.0  # weight of J3 (upper-arm roll) in the line-path IK (CellKinematics): 0 = J3 stays at its start value
HOVER_CLEAR = 0.05  # m, bowl approach: hover above the object's highest possible point (the generator's retreat clearance)


def make_kinematics_cls():
    from datagen.generators.common import Kinematics

    class CellKinematics(Kinematics):
        """The generator's Kinematics with one change for this cell: the straight-line IK (ik_near) resolves the
        arm's redundancy by moving J3 (upper-arm roll) J3_WEIGHT times as readily as the other joints (weighted damped
        least squares, dq = W J^T (J W J^T + damping^2 I)^-1 e); J3_WEIGHT = 0 keeps J3 at its start value (0).
        Why: the Enlight stands 0.015 m above the table here (0.15 m in the pedestal cell), so tool-down poses over
        the work area put its upper arm near vertical (start configuration J2 = -0.038 rad), where the J1 and J3 axes
        align. There the unweighted least-squares step splits a sideways motion between J1 and J3 and flips between
        the two as J2 changes sign, with J3 jumps larger than MAX_JOINT_JUMP (0.1 rad) within 2 mm of tool travel;
        the line then fails and the generator falls back to RRT. With J3 kept at its start value (0) the arm behaves
        as a 6-joint arm, which has no singularity over the work area."""

        def ik_near(self, target, q_seed, iters: int = 50, damping: float = 1e-3, tol_p: float = 1e-5,
                    tol_r: float = 1e-4):
            from transforms3d.axangles import mat2axangle
            from transforms3d.quaternions import quat2mat

            Rt = quat2mat(target[3:])

            def err(pose):
                ax, ang = mat2axangle(Rt @ quat2mat(pose[3:]).T)
                return np.concatenate([target[:3] - pose[:3], np.asarray(ax) * ang])

            w = np.ones(7)
            w[2] = J3_WEIGHT
            Wq = np.diag(w)
            q = np.asarray(q_seed, dtype=float).copy()
            h = 1e-6
            for _ in range(iters):
                e = err(self.tcp_base(q))
                if np.linalg.norm(e[:3]) < tol_p and np.linalg.norm(e[3:]) < tol_r:
                    return q
                J = np.empty((6, 7))
                for j in range(7):
                    q2 = q.copy()
                    q2[j] += h
                    J[:, j] = (e - err(self.tcp_base(q2))) / h
                q = q + Wq @ J.T @ np.linalg.solve(J @ Wq @ J.T + damping ** 2 * np.eye(6), e)
            return None

    return CellKinematics


def make_runner_cls():
    from datagen.generators import analytical as A

    class ExpertRunner(A.Runner):
        """The generator's Runner, plus per step: the largest contact force and whether the force limit acted."""

        def __init__(self, env, chk, kin):
            super().__init__(env, chk, kin)
            self.force_max: list[float] = []
            self.force_active: list[bool] = []

        def move(self, phase, pose, v, gap=None, use_attach=False):
            """Bowl task, approach: first to HOVER_CLEAR above the object's highest possible point (the pre-grasp's
            orientation), then straight down to the pre-grasp. Why: from this cell's start pose (0.26 m above the
            table, closer to the Enlight than the pedestal cell's start), the straight line to the pre-grasp (4-8 cm
            above the grasp) comes in at a shallow angle and its last centimetres clip the top of tall objects (soup
            can, foam brick); the generator then falls back to RRT, whose paths can leave the SafetyEnvelope's box or
            run out of time."""
            if phase == "approach" and hasattr(self.u, "obj"):
                top = float(self.u.obj.pose.p[0, 2] + self.u.obj_reach[0])
                z = top + HOVER_CLEAR
                if z > float(pose.p[2]) + 1e-3:
                    super().move(phase, sapien.Pose([float(pose.p[0]), float(pose.p[1]), z], pose.q), v, gap, use_attach)
                    self.flags["hover"] = True
            return super().move(phase, pose, v, gap, use_attach)

        def step(self, q7, gap):
            try:
                return super().step(q7, gap)
            finally:
                lim = self.u.arm_limiter()
                while len(self.force_max) < self.steps:
                    self.force_max.append(float(lim.step_max_force))
                    self.force_active.append(bool(lim.step_active))

    return ExpertRunner


def solve_drawer_cell(r, rng):
    """The generator's drawer solver with one change for this cell: of the two tool yaws that push equally (closing
    axis +-, the closed fingers are symmetric), the one closer to the current tool yaw, as the generator's bowl grasps
    choose theirs (analytical.grasp_candidates). The generator's own rule "tool x = the drawer's outward normal, as in
    READY_Q" asks for a turn of about 180 deg from this cell's start pose (DROID's home orientation), which drives J7
    into its -2 pi limit on the way."""
    from datagen.generators import analytical as A
    from datagen.motionplanning import task_poses as TP

    v1 = TP.drawer_push_axes
    y_now = r.u.agent.tcp_pose.to_transformation_matrix()[0, :3, 1].cpu().numpy().astype(float)

    def axes(env, i=0):
        push, closing = v1(env, i)
        if float(np.dot(closing, y_now)) < 0.0:
            closing = -closing
            r.flags["drawer_yaw_flipped"] = True
        return push, closing

    TP.drawer_push_axes = axes
    try:
        return A.solve_drawer(r, rng)
    finally:
        TP.drawer_push_axes = v1


def run_seeds(args, seeds: list[int], proc_id: int, save_seeds: set[int]) -> tuple[str, list[dict]]:
    import torch

    torch.set_num_threads(1)
    from datagen.generators import analytical as A
    from datagen.generators.common import (DatagenRecorder, envelope_margins, envelope_violations, git_commit,
                                           joint_limit_violations)
    from datagen.motionplanning import task_poses as TP

    Runner = make_runner_cls()
    Kinematics = make_kinematics_cls()
    env = make_env(args.task)
    out_dir = pathlib.Path(os.environ["DG_TRAJ"]) / "armswap_expert" / TASKS[args.task]
    name = args.name + (f".{proc_id}" if args.num_procs > 1 else "")
    env = DatagenRecorder(env, output_dir=str(out_dir), trajectory_name=name, source_type="analytical",
                          source_desc="datagen/armswap/expert.py (datagen/generators/analytical.py in the table_pad cell)")
    commit = git_commit()
    solve = A.solve_bowl if args.task == "bowl" else solve_drawer_cell
    chk = kin = None
    rows = []
    for seed in seeds:
        t0 = time.time()
        env.reset(seed=seed, options=dict(reconfigure=True))
        u = env.unwrapped
        if chk is None:
            chk = TP.IKChecker(env)
            kin = Kinematics(chk.planner)
        meta = {"generator": "analytical", "task": TASKS[args.task], "seed": seed, "code_commit": commit,
                "cell": "table_pad", "control_hz": float(u.control_freq), "instruction": u.instructions()[0]}
        if args.task == "bowl":
            from datagen.tasks.put_in_bowl import OBJECT_NAMES

            meta.update(object_id=u.model_ids[0], object=OBJECT_NAMES[u.model_ids[0]])
        env.episode_meta = meta
        r = Runner(env, chk, kin)
        cls, detail = None, ""
        try:
            solve(r, np.random.default_rng([GEN_RNG_SALT, seed]))
        except A.EpisodeEnd as e:
            cls, detail = e.cls, e.detail
        except Exception as e:  # an unexpected planner error counts as a failed plan (as in the generator)
            cls, detail = A.PLAN, f"exception: {e!r} {traceback.format_exc(limit=2)}"
        success = r.success()
        row = {"seed": seed, "steps": r.steps, "success": success, "instruction": meta["instruction"],
               "rrt_segments": r.flags.get("rrt_segments", 0), "rrt_phases": r.flags.get("rrt_phases", []),
               "hover": bool(r.flags.get("hover", False)), "drawer_yaw_flipped": bool(r.flags.get("drawer_yaw_flipped", False)),
               "force_limit_active_steps": int(np.sum(r.force_active)),
               "force_max_n": float(np.max(r.force_max)) if r.force_max else 0.0,
               "steps_force_above_limit": int(np.sum(np.asarray(r.force_max) > 20.0))}
        if args.task == "bowl":
            row["object"] = meta["object"]
        env_v = []
        if r.steps:
            env_v = envelope_violations(np.array(r.meas), np.array(r.cmd_tcp), np.array(r.cmd_gap), r.dt)
            row["clipped_commands"] = len(env_v)
            row["margins"] = envelope_margins(np.array(r.meas), np.array(r.cmd_tcp))
        if success:
            cls = None
            if r.steps:
                jl_t = joint_limit_violations(kin, np.array(r.q_target))
                jl_m = joint_limit_violations(kin, np.array(r.q_meas))
                if env_v or jl_t or jl_m:
                    cls = A.LIMITS
                    detail = json.dumps({"envelope": env_v[:5], "n_envelope": len(env_v), "joint_target": jl_t[:5],
                                         "joint_measured": jl_m[:5]})
        elif cls is None:
            cls = A.classify_end(r, V1_IDS[args.task])
        row.update(cls=cls, detail=detail, kept=success and cls is None, wall_s=round(time.time() - t0, 2))
        save = seed in save_seeds and r.steps > 0
        if save:
            env.step_extras["force_max_n"] = [np.float32(x) for x in r.force_max]
            env.step_extras["force_limit_active"] = [np.bool_(x) for x in r.force_active]
            env.episode_meta.update(success=bool(success), kept=bool(row["kept"]), cls=cls, length=r.steps,
                                    params=r.params)
        env.flush_trajectory(save=save)
        row["saved"] = save
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k not in ("margins",)}), flush=True)
    path = env._h5_file.filename
    env.close()
    return path, rows


def summarise(args, rows: list[dict], out: str, wall: float) -> dict:
    from datagen.generators.analytical import FAILURE_CLASSES

    def stats(rr):
        n = len(rr)
        return {"n": n, "solved": sum(1 for r in rr if r["kept"]), "success_predicate": sum(1 for r in rr if r["success"]),
                "failures_by_class": {c: sum(1 for r in rr if r["cls"] == c) for c in FAILURE_CLASSES}}

    s = {"task": TASKS[args.task], "seeds": [rows[0]["seed"], rows[-1]["seed"]], "all": stats(rows),
         "check": dict(stats(rows), required=95, pass_=bool(len(rows) >= 100 and sum(r["kept"] for r in rows) >= 95)),
         "force_limit": {"episodes_active": sum(1 for r in rows if r["force_limit_active_steps"] > 0),
                         "active_steps_total": int(sum(r["force_limit_active_steps"] for r in rows)),
                         "episodes_force_above_limit_any_step": sum(1 for r in rows if r["steps_force_above_limit"] > 0),
                         "force_max_n_median": float(np.median([r["force_max_n"] for r in rows]))},
         "clipped_commands_total": int(sum(r.get("clipped_commands", 0) for r in rows)),
         "episodes_with_clipped_commands": sum(1 for r in rows if r.get("clipped_commands", 0) > 0),
         "trajectories": out, "saved_seeds": [r["seed"] for r in rows if r["saved"]], "wall_s": round(wall, 1),
         "num_procs": args.num_procs,
         "length_kept": {"mean": float(np.mean([r["steps"] for r in rows if r["kept"]])) if any(r["kept"] for r in rows) else None,
                         "max": int(max([r["steps"] for r in rows if r["kept"]], default=0))}}
    if args.task == "bowl":
        s["by_object"] = {o: stats([r for r in rows if r["object"] == o]) for o in sorted({r["object"] for r in rows})}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=sorted(TASKS), required=True)
    ap.add_argument("--seeds", default="40000000:40000100", help="start:stop")
    ap.add_argument("--num-procs", type=int, default=4)
    ap.add_argument("--name", required=True)
    ap.add_argument("--save-first", type=int, default=20, help="record the first N seeds whatever their outcome")
    args = ap.parse_args()
    a, b = (int(x) for x in args.seeds.split(":"))
    seeds = list(range(a, b))
    save_seeds = set(seeds[: args.save_first])
    t0 = time.time()
    if args.num_procs > 1:
        chunks = [seeds[i::args.num_procs] for i in range(args.num_procs)]
        with mp.get_context("spawn").Pool(args.num_procs) as pool:
            res = pool.starmap(run_seeds, [(args, c, i, save_seeds) for i, c in enumerate(chunks)])
        from mani_skill.trajectory.merge_trajectory import merge_trajectories

        paths = [r[0] for r in res]
        out = paths[0][: -len(".0.h5")] + ".h5"
        merge_trajectories(out, paths)
        for p in paths:
            os.remove(p)
            os.remove(p.replace(".h5", ".json"))
        rows = sorted([r for _, rr in res for r in rr], key=lambda r: r["seed"])
    else:
        out, rows = run_seeds(args, seeds, 0, save_seeds)
    s = summarise(args, rows, out, time.time() - t0)
    dst = DATA_ROOT / "eval/armswap" / f"expert_{args.name}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(dict(s, rows=rows), indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
