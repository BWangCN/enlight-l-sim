#!/usr/bin/env python3
"""Episode length, smoothness and grasp-pose spread of a dataset.

A dataset = the first --n kept episodes by seed of a master recording (the selection of the render cache and the
datasets, datagen/dataset/render_cache.py select; --n 500 = the Diffusion Policy demonstrations).
  length:     control steps T per episode.
  smoothness: the smoothness metric (datagen/generators/common.py smoothness): per episode, the 95th percentile of
              |second difference| of the commanded tool position, mm/step^2.
  grasp-pose spread (the task's simulator state at one recorded step, exact state replay on the CPU backend):
    bowl:   grasp step = the first recorded state with the object's centre >= 1 cm above its height at t = 0.
            Tool position relative to the object's centre (base-frame axes, mm); tool tilt = angle between the
            tool axis (grav_tcp z) and straight down (deg); grasp yaw = angle about the vertical from the object's
            x axis to the gripper's closing axis (gripper base y), folded to [-45, 45) deg for the cube (L0, 90-deg
            symmetry) and to [-90, 90) deg otherwise.
    drawer: contact step = the first recorded state with the drawer closed by >= 2 mm from its opening at t = 0.
            Tool position relative to the task's nominal push point at that opening (push_tcp_pos) in the
            cabinet's axes (x = out of the drawer front, towards the robot: the push runs along -x; y = lateral;
            z = vertical; mm) and the tool tilt.
  Spread = standard deviation and interquartile range over the episodes (and percentiles 5/50/95).
Writes $DG_LOGS/dataset_stats/dataset_stats_<name>.json.
Usage: source env.sh && taskset -c $DATAGEN_CPUS $DG_PY datagen/scripts/dataset_stats.py \
           --master $DG_TRAJ/analytical/EnlightCloseDrawer-v1/drawer.h5 --name analytical_drawer --n 1000
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import subprocess
import time

import numpy as np

LIFT_M = 0.01
CLOSE_M = 0.002


def _fold(deg: float, period: float) -> float:
    return float((deg + period / 2) % period - period / 2)


def worker(master: str, jobs: list[dict]) -> list[dict]:
    import h5py
    import torch

    torch.set_num_threads(1)
    from mani_skill.utils import common

    from datagen.generators.common import smoothness
    from datagen.generators.replay import load_states, make_env, reset_like, state_at

    mj = json.loads(pathlib.Path(master).with_suffix(".json").read_text())
    env = make_env(mj["env_info"], obs_mode="none")
    u = env.unwrapped
    bowl = mj["env_info"]["env_id"] == "EnlightPutInBowl-v1"
    rows = []
    with h5py.File(master, "r") as f:
        for ep in jobs:
            traj = f[f"traj_{ep['episode_id']}"]
            T = len(traj["actions"])
            row = {"seed": ep["seed"], "T": T, "smoothness": smoothness(traj["extras/cmd_tcp_pose"][()]),
                   "object": ep.get("object")}
            states = load_states(traj)
            reset_like(env, ep)
            u.set_state_dict(state_at(states, 0))
            if bowl:
                z0 = float(common.to_numpy(u.obj.pose.p)[0, 2])
                obj_z = states["actors"]["object"][:, 2]
                hit = np.nonzero(obj_z >= z0 + LIFT_M)[0]
            else:
                o0 = float(common.to_numpy(u.opening)[0])
                op = []
                for t in range(T + 1):
                    u.set_state_dict(state_at(states, t))
                    op.append(float(common.to_numpy(u.opening)[0]))
                hit = np.nonzero(np.array(op) <= o0 - CLOSE_M)[0]
            if len(hit) == 0:
                row["event_step"] = None
                rows.append(row)
                continue
            t = int(hit[0])
            u.set_state_dict(state_at(states, t))
            R_tcp = common.to_numpy(u.agent.tcp.pose.to_transformation_matrix())[0, :3, :3]
            tcp = common.to_numpy(u.agent.tcp.pose.p)[0]
            tilt = float(np.degrees(np.arccos(np.clip(-R_tcp[2, 2], -1.0, 1.0))))
            row.update(event_step=t, tilt_deg=tilt)
            if bowl:
                obj = common.to_numpy(u.obj.pose.p)[0]
                R_obj = common.to_numpy(u.obj.pose.to_transformation_matrix())[0, :3, :3]
                y_g = common.to_numpy(u.agent.gripper_base.pose.to_transformation_matrix())[0, :3, 1]
                a_obj = np.degrees(np.arctan2(R_obj[1, 0], R_obj[0, 0]))
                a_g = np.degrees(np.arctan2(y_g[1], y_g[0]))
                period = 90.0 if mj["env_info"]["env_kwargs"].get("level") == "L0" else 180.0
                row.update(offset_mm=((tcp - obj) * 1000.0).tolist(), yaw_deg=_fold(a_g - a_obj, period),
                           yaw_period_deg=period)
            else:
                push = common.to_numpy(u.push_tcp_pos())[0]
                x = common.to_numpy(u.cabinet_x_axis())[0]
                x = x / np.linalg.norm(x)
                zv = np.array([0.0, 0.0, 1.0])
                y = np.cross(zv, x)
                y /= np.linalg.norm(y)
                d = tcp - push
                row.update(offset_mm=[float(d @ x) * 1000.0, float(d @ y) * 1000.0, float(d @ zv) * 1000.0])
            rows.append(row)
    env.close()
    return rows


def spread(v) -> dict:
    v = np.asarray([x for x in v if x is not None], dtype=float)
    if len(v) == 0:
        return {"n": 0}
    p5, p25, p50, p75, p95 = np.percentile(v, [5, 25, 50, 75, 95])
    return {"n": int(len(v)), "mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "iqr": float(p75 - p25), "p5": float(p5), "p50": float(p50), "p95": float(p95)}


def main():
    from datagen.dataset.render_cache import select

    ap = argparse.ArgumentParser()
    ap.add_argument("--master", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--num-procs", type=int, default=4)
    args = ap.parse_args()
    mj = json.loads(pathlib.Path(args.master).with_suffix(".json").read_text())
    eps = select(mj, args.n)
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.num_procs) as pool:
        rows = [r for rr in pool.starmap(worker, [(args.master, eps[k::args.num_procs]) for k in range(args.num_procs)])
                for r in rr]
    rows.sort(key=lambda r: r["seed"])
    ev = [r for r in rows if r.get("event_step") is not None]
    bowl = mj["env_info"]["env_id"] == "EnlightPutInBowl-v1"
    axes = ("x", "y", "z")
    out = {"name": args.name, "master": args.master, "n": len(rows), "env_id": mj["env_info"]["env_id"],
           "level": mj["env_info"]["env_kwargs"].get("level"),
           "event": "grasp (object lifted >= 1 cm)" if bowl else "contact (drawer closed by >= 2 mm)",
           "length": spread([r["T"] for r in rows]), "smoothness_mm_per_step2": spread([r["smoothness"] for r in rows]),
           "event_found": len(ev), "event_step": spread([r["event_step"] for r in ev]),
           "offset_mm": {a: spread([r["offset_mm"][i] for r in ev]) for i, a in enumerate(axes)},
           "offset_frame": "base-frame axes, tool minus object centre" if bowl else
                           "cabinet axes (x out of the drawer front, y lateral, z up), tool minus nominal push point",
           "tilt_deg": spread([r["tilt_deg"] for r in ev])}
    if bowl:
        out["yaw_deg"] = spread([r["yaw_deg"] for r in ev])
        out["yaw_period_deg"] = ev[0]["yaw_period_deg"] if ev else None
    out.update(git=subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
               dirty=bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                                         text=True).stdout.strip()),
               wall_s=round(time.time() - t0, 1), rows=rows)
    logs = pathlib.Path(os.environ["DG_LOGS"]) / "dataset_stats"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / f"dataset_stats_{args.name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
