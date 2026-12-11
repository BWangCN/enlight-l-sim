"""Grasp-and-hold check of the arm-swap task: the cube and each of the three L1 objects, 20 of 20, on the simulated DROID Franka (datagen/armswap/franka_robotiq.py).

    python -m datagen.armswap.check_grasp_hold [--form position|velocity] [--trials 20]

Setup: the bowl task's Franka variant (condition A: the Franka present, no Enlight, no pad; contact-force limit
on), one object identity per run (object_ids = [obj]), trials on seeds 41000000.. (a range used by nothing
else). The robot is driven through its DROID control path (droid_joint_position: absolute joint targets; or
droid_joint_velocity) by the oracle (oracle.py, script "hold"), re-planning every 8 steps like the models:
pre-grasp -> grasp (top-down from the object's oriented bounding box) -> close (gripper action 1) -> lift 0.15 m ->
hold 2 s -> move 0.15 m sideways at 0.15 m/s -> settle 1 s.
A trial succeeds when (as in part c of datagen/scripts/check_robot.py): (i) the agent's is_grasping holds at the end; (ii) the object's centre
is at least 0.12 m above its resting height at the end; (iii) no slip: the object's pose in the tool frame, taken
when the close phase ends (object still on the table), changes by at most 5 mm and 5 deg at each later snapshot
(end of lift, of hold, of the sideways move, of the settle). Trials end after the settle or at 450 steps.
Writes $DATA_ROOT/eval/armswap/check_grasp_hold_<form>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

import numpy as np

DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])
SEED0 = 41000000
LIFT_MIN = 0.12
SLIP_MM, SLIP_DEG = 5.0, 5.0
MAX_STEPS = 450


def rel_pose(u) -> np.ndarray:
    Tt = u.agent.tcp_pose.to_transformation_matrix()[0].double().numpy()
    To = u.obj.pose.to_transformation_matrix()[0].double().numpy()
    return np.linalg.inv(Tt) @ To


def trial(env, seed: int, form: str) -> dict:
    from datagen.armswap.oracle import REPLAN_EVERY, Oracle, _rot_angle

    env.reset(seed=seed, options={"reconfigure": True})
    u = env.unwrapped
    z_rest = float(u.obj.pose.p[0, 2])
    orc = Oracle(env, form, "hold")
    snaps, phase_prev = {}, orc.phase
    chunk = None
    forces = []
    t = 0
    for t in range(MAX_STEPS):
        if t % REPLAN_EVERY == 0:
            q = u.agent.arm_qpos[0].double().numpy()
            chunk = orc.chunk(q)
            if orc.phase != phase_prev:
                snaps[phase_prev] = rel_pose(u)  # the pose when the previous phase ended
                phase_prev = orc.phase
            if orc.phase == "settle" and orc.steps_in_phase > 8 * 2:
                break
        env.step(chunk[t % REPLAN_EVERY].astype(np.float32))
        forces.append(float(np.max(u.agent.controller.controllers["arm"].limiter.step_max_force)))
    snaps["end"] = rel_pose(u)
    grasped = bool(u.agent.is_grasping(u.obj)[0])
    lift = float(u.obj.pose.p[0, 2]) - z_rest
    ref = snaps.get("close")
    slips = {}
    if ref is not None:
        for k in ("lift", "hold", "sideways", "end"):
            if k in snaps:
                d = np.linalg.inv(ref) @ snaps[k]
                slips[k] = {"mm": float(1000 * np.linalg.norm(d[:3, 3])), "deg": float(np.degrees(_rot_angle(np.eye(3), d[:3, :3])))}
    no_slip = ref is not None and len(slips) == 4 and all(v["mm"] <= SLIP_MM and v["deg"] <= SLIP_DEG for v in slips.values())
    return {"seed": seed, "object": u.model_ids[0], "success": bool(grasped and lift >= LIFT_MIN and no_slip),
            "grasped": grasped, "lift_m": lift, "no_slip": bool(no_slip), "slip": slips, "steps": t + 1,
            "phase_end": orc.phase, "timeouts": orc.timeouts, "force_max_n": float(max(forces) if forces else 0.0)}


def main() -> None:
    import gymnasium as gym

    import datagen.armswap.tasks as T

    ap = argparse.ArgumentParser()
    ap.add_argument("--form", default="position", choices=["position", "velocity"])
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--objects", default=",".join(T.BOWL_OBJECTS))
    args = ap.parse_args()
    t0 = time.time()
    rows = []
    for obj in args.objects.split(","):
        env = gym.make("ArmSwapPutInBowl-v1", robot="franka", object_ids=[obj], obs_mode="none",
                       control_mode=f"droid_joint_{args.form}", sim_backend="physx_cpu")
        for k in range(args.trials):
            r = trial(env, SEED0 + k, args.form)
            rows.append(r)
            print(obj, r["seed"], r["success"], round(r["lift_m"], 3), r["grasped"], r["no_slip"], r["phase_end"], r["timeouts"],
                  {k2: round(v["mm"], 1) for k2, v in r["slip"].items()}, flush=True)
        env.close()
    by = {}
    for obj in args.objects.split(","):
        rr = [r for r in rows if r["object"] == obj]
        by[obj] = {"n": len(rr), "success": sum(r["success"] for r in rr), "grasped": sum(r["grasped"] for r in rr),
                   "no_slip": sum(r["no_slip"] for r in rr), "timeouts": sum(bool(r["timeouts"]) for r in rr)}
    res = {"form": args.form, "trials_per_object": args.trials, "seeds": [SEED0, SEED0 + args.trials - 1], "by_object": by,
           "pass": all(v["success"] == v["n"] == args.trials for v in by.values()), "rows": rows, "wall_s": round(time.time() - t0, 1)}
    out = DATA_ROOT / f"eval/armswap/check_grasp_hold_{args.form}.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
