#!/usr/bin/env python3
"""Reset checks: of N sampled resets per task, the fraction that starts without
interpenetration and has collision-free IK solutions, inside the bridge's joint and workspace limits, for the
poses the task needs (datagen/motionplanning/task_poses.py).

Per reset (CPU backend, seed s = 0..N-1, reconfigured so that object identities and drawer sizes are drawn
again):
  interpenetration  one physics step (1/sim_freq s) from the reset state with the arm's drives holding the
                    reset configuration, then every contact point of the step: the reset fails if any point
                    has a separation below -PEN_TOL (penetration deeper than 1 mm);
  IK                mplib IK of each task pose from the reset configuration (planning URDF = the bridge's
                    soft joint limits; table, pedestal and the task objects as boxes; gripper joints fixed at
                    the pad gap the task has at that pose); the solution must be collision-free;
  workspace         each pose's tool position inside the SafetyEnvelope workspace box (base frame).
Poses: EnlightPutInBowl-v1 pre_grasp and grasp (object as its oriented bounding box, bowl as a cylinder,
gripper pre-shaped to the object width + 2 cm), above_bowl (gripper at the object width, object removed from
the world); EnlightCloseDrawer-v1 above_front, pre_push (drawer as simulated) and push_end (drawer at 5 mm),
gripper closed.

Writes $DG_LOGS/resets/resets_<task>.json. Usage:
  source env.sh && $DG_PY datagen/scripts/check_resets.py --task bowl --level L2 --n 2000
  source env.sh && $DG_PY datagen/scripts/check_resets.py --task drawer --n 2000
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import subprocess
import time

import gymnasium as gym
import numpy as np

PEN_TOL = 0.001  # m
PASS_FRACTION = 0.99


def git_state() -> dict:
    repo = pathlib.Path(__file__).resolve().parents[2]
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "datagen"], capture_output=True, text=True).stdout.strip()
    return {"commit": head, "datagen_dirty": bool(dirty)}


def penetration(u) -> tuple[float, str]:
    """One physics step, then the deepest penetration (m, >= 0) over all contact points and its pair."""
    u.scene.px.step()
    worst, pair = 0.0, ""
    for c in u.scene.px.get_contacts():
        for pt in c.points:
            if -pt.separation > worst:
                worst = float(-pt.separation)
                pair = f"{c.bodies[0].entity.name} | {c.bodies[1].entity.name}"
    return worst, pair


def bowl_reset(env, chk, TP) -> dict:
    u = env.unwrapped
    P = TP.bowl_task_poses(env)
    objs = TP.bowl_task_objects(env)
    out = {"object": u.model_ids[0]}
    chk.set_objects(objs)
    q_pre = TP.robot_qpos_with_gap(env, P["preshape_gap"])
    for k in ("pre_grasp", "grasp"):
        out[f"ik_{k}"] = chk.ik(P[k], q_pre)[0]
        out[f"ws_{k}"] = TP.in_workspace(P[k])
    chk.set_objects({"bowl": objs["bowl"]})
    out["ik_above_bowl"] = chk.ik(P["above_bowl"], TP.robot_qpos_with_gap(env, min(P["width"], 0.100)))[0]
    out["ws_above_bowl"] = TP.in_workspace(P["above_bowl"])
    return out


def drawer_reset(env, chk, TP) -> dict:
    from datagen.tasks import close_drawer as CD

    u = env.unwrapped
    P = TP.drawer_task_poses(env)
    q_closed = TP.robot_qpos_with_gap(env, 0.0)
    out = {"opening": round(P["opening"], 4), "layout_found": bool(u.layout_found[0])}
    chk.set_boxes({f"drawer{k}": b for k, b in enumerate(TP.drawer_boxes(env))})
    for k in ("above_front", "pre_push"):
        out[f"ik_{k}"] = chk.ik(P[k], q_closed)[0]
        out[f"ws_{k}"] = TP.in_workspace(P[k])
    chk.set_boxes({f"drawer{k}": b for k, b in enumerate(TP.drawer_boxes(env, opening=CD.END_OPEN))})
    out["ik_push_end"] = chk.ik(P["push_end"], q_closed)[0]
    out["ws_push_end"] = TP.in_workspace(P["push_end"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["bowl", "drawer"], required=True)
    ap.add_argument("--level", default="L2")
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()
    git = git_state()  # at start: the code that runs, not later edits to the tree

    import mani_skill.envs  # noqa: F401
    import datagen.tasks  # noqa: F401
    from datagen.motionplanning import task_poses as TP

    if args.task == "bowl":
        env_id, kw, fn, tag = "EnlightPutInBowl-v1", dict(level=args.level), bowl_reset, f"bowl_{args.level}"
    else:
        env_id, kw, fn, tag = "EnlightCloseDrawer-v1", {}, drawer_reset, "drawer"
    env = gym.make(env_id, obs_mode="none", control_mode="pd_joint_pos", sim_backend="physx_cpu", **kw)
    env.reset(seed=0)
    chk = TP.IKChecker(env)
    records, t0 = [], time.time()
    for seed in range(args.n):
        env.reset(seed=seed, options=dict(reconfigure=True))
        rec = {"seed": seed}
        rec.update(fn(env, chk, TP))  # poses and IK from the reset state, before the physics step
        pen, pair = penetration(env.unwrapped)
        rec["penetration_mm"] = round(pen * 1000, 4)
        rec["penetration_pair"] = pair
        rec["no_interpenetration"] = pen <= PEN_TOL
        checks = [k for k in rec if k.startswith(("ik_", "ws_"))] + ["no_interpenetration"]
        rec["ok"] = all(bool(rec[k]) for k in checks)
        records.append(rec)
        if (seed + 1) % 200 == 0:
            print(f"{tag}: {seed + 1} resets, ok {np.mean([r['ok'] for r in records]):.4f}, {time.time() - t0:.0f} s", flush=True)
    checks = [k for k in records[0] if k.startswith(("ik_", "ws_"))] + ["no_interpenetration"]
    fails = collections.Counter(k for r in records for k in checks if not r[k])
    pens = np.array([r["penetration_mm"] for r in records])
    res = {
        "task": env_id, **kw, "n": args.n, "seeds": f"0-{args.n - 1}", "pen_tol_mm": PEN_TOL * 1000,
        "ok_fraction": float(np.mean([r["ok"] for r in records])),
        "failures_by_check": dict(fails),
        "penetration_mm": {"median": float(np.median(pens)), "p99": float(np.percentile(pens, 99)), "max": float(pens.max())},
        "worst_pairs": collections.Counter(r["penetration_pair"] for r in records if r["penetration_mm"] > 0.1).most_common(8),
        "failed": [r for r in records if not r["ok"]][:50],
        "pass": bool(np.mean([r["ok"] for r in records]) >= PASS_FRACTION),
        "wall_s": round(time.time() - t0, 1),
        "git": git,
    }
    if args.task == "bowl":
        per_obj = collections.defaultdict(list)
        for r in records:
            per_obj[r["object"]].append(r["ok"])
        res["ok_by_object"] = {k: [len(v), float(np.mean(v))] for k, v in sorted(per_obj.items())}
    else:
        res["layout_found_fraction"] = float(np.mean([r["layout_found"] for r in records]))
    out = pathlib.Path(os.environ["DG_LOGS"]) / "resets" / f"resets_{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "failed"}, indent=1))
    print(f"resets {tag}: {'PASS' if res['pass'] else 'FAIL'} ({res['ok_fraction']:.4f} >= {PASS_FRACTION})")


if __name__ == "__main__":
    main()
