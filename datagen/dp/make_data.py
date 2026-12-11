#!/usr/bin/env python3
"""ManiSkill-format demonstration files for state-based Diffusion Policy (the layout that ManiSkill's
examples/baselines/diffusion_policy reads: traj_<i>/obs (T+1, D), traj_<i>/actions (T, A)), from a master recording.

Episodes: the first --n kept episodes by seed, the same selection and order as the render cache
(datagen/dataset/render_cache.py, select): demonstration i = dataset episode i.
Observations: the task's state observation (obs_mode "state", flattened; D = 68 bowl, 61 drawer, identical in
every control mode), produced by ACTION replay of the recording in its own control mode from the recorded reset
(exact, datagen/scripts/check_replay.py): obs[t] = the observation after t steps, obs[0] the reset observation. Not by setting the recorded
states: contact-based entries (is_grasped) are not part of the simulator state.
Labels (datagen/dp/common.py, LABELS), built with datagen/dataset/layout.py (build_rows) from the per-step
quantities of the render cache when the set has one (then they equal the dataset's rows exactly), else
from the same quantities read during the replay (tool pose, pad gap, joints from the agent; commands from the
recording, as render_cache.py takes them): cmd = [cmd_joint_target, cmd_gripper_gap] (T, 8).
Checks per episode, written to the JSON: the replay ends with the success predicate true; the replayed final
simulator state equals the recorded one (max abs difference); with a render cache, the replay's readings against
the cache's (max abs difference per field: joints, velocities, gap and commands are expected to be identical; the
tool pose differs by float32 rounding, up to about 1e-7 m, because PhysX reports link poses from the simulation
after a step and from forward kinematics after a state is set).
Writes $DG_DATASETS/dp/<name>/n<n>.h5 + .json.
Usage: source env.sh && taskset -c $DATAGEN_CPUS $DG_PY datagen/dp/make_data.py \
           --master $DG_TRAJ/analytical/EnlightCloseDrawer-v1/drawer.h5 --name analytical_drawer --n 500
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

from datagen.dp.common import LABELS


def flat(d: dict, p: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{p}{k}/"))
        else:
            out[f"{p}{k}"] = np.asarray(v)
    return out


def worker(master: str, name: str, jobs: list[tuple[int, dict]]) -> list[dict]:
    import h5py
    import torch

    torch.set_num_threads(1)
    from mani_skill.utils import common

    from datagen.dataset.layout import ACTION_SLICES, build_rows
    from datagen.generators.replay import load_states, make_env, reset_like

    mj = json.loads(pathlib.Path(master).with_suffix(".json").read_text())
    env = make_env(mj["env_info"], obs_mode="state")
    u = env.unwrapped
    cache_dir = pathlib.Path(os.environ["DG_DATASETS"]) / "cache" / name
    out = []
    with h5py.File(master, "r") as f:
        for idx, ep in jobs:
            traj = f[f"traj_{ep['episode_id']}"]
            acts = traj["actions"][()]
            T = len(acts)
            o, _ = reset_like(env, ep)
            obs = [common.to_numpy(o)[0]]
            rob = {"tcp_pose": [], "gripper_gap": [], "joint_position": [], "joint_velocity": []}

            def read():
                rob["tcp_pose"].append(common.to_numpy(u.agent.tcp_pose7_base()[0]))
                rob["gripper_gap"].append(float(common.to_numpy(u.agent.gripper_width)[0]))
                rob["joint_position"].append(common.to_numpy(u.agent.arm_qpos[0]))
                rob["joint_velocity"].append(common.to_numpy(u.agent.arm_qvel[0]))

            read()
            for a in acts:
                o, _, _, _, info = env.step(torch.as_tensor(a[None], dtype=torch.float32))
                obs.append(common.to_numpy(o)[0])
                read()
            success_end = bool(info["success"][0])
            rec_final = flat(load_states(traj))
            now = flat(common.to_numpy(u.get_state_dict()))
            final_diff = max(float(np.abs(now[k][0].astype(np.float64) - rec_final[k][T].astype(np.float64)).max())
                             for k in rec_final)
            ex = traj["extras"]
            if "cmd_joint_target" in ex:  # RL roll-out
                cmd_q = ex["cmd_joint_target"][()]
            else:  # analytical generator, pd_joint_pos: the action is the joint target
                assert mj["env_info"]["env_kwargs"]["control_mode"] == "pd_joint_pos"
                cmd_q = acts[:, :7]
            c = {k: np.asarray(v, dtype=np.float64) for k, v in rob.items()}
            c.update(cmd_joint_target=np.asarray(cmd_q, np.float64),
                     cmd_gripper_gap=traj["env_states"]["controller"]["gripper"]["gap_command"][()][1:].astype(np.float64),
                     cmd_tcp_pose=ex["cmd_tcp_pose"][()].astype(np.float64))
            cache_diff = None
            cp = cache_dir / f"ep_{idx:06d}.npz"
            if cp.exists():
                cz = np.load(cp)
                cache_diff = {k: float(np.abs(cz[k] - c[k]).max()) for k in c}
                c = {k: cz[k] for k in c}  # labels from the cache = the dataset's rows
            _, action = build_rows(c)
            labels = {lab: np.concatenate([action[:, slice(*ACTION_SLICES[fld])] for fld in spec["fields"]], axis=1)
                      for lab, spec in LABELS.items()}
            out.append({"index": idx, "seed": ep["seed"], "episode_id": ep["episode_id"], "T": T,
                        "object": ep.get("object"), "reset_kwargs": ep["reset_kwargs"],
                        "obs": np.stack(obs).astype(np.float32), "labels": labels, "success_end": success_end,
                        "final_state_max_abs_diff": final_diff, "cache_diff": cache_diff,
                        "label_source": "render cache" if cache_diff is not None else "replay"})
            print(json.dumps({k: out[-1][k] for k in ("index", "seed", "T", "success_end", "final_state_max_abs_diff",
                                                     "cache_diff")}), flush=True)
    env.close()
    return out


def main():
    import h5py

    from datagen.dataset.render_cache import select

    ap = argparse.ArgumentParser()
    ap.add_argument("--master", required=True)
    ap.add_argument("--name", required=True, help="set name (as the render cache)")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--num-procs", type=int, default=6)
    args = ap.parse_args()
    mj = json.loads(pathlib.Path(args.master).with_suffix(".json").read_text())
    eps = select(mj, args.n)
    jobs = list(enumerate(eps))
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.num_procs) as pool:
        rows = sorted([r for rr in pool.starmap(worker, [(args.master, args.name, jobs[k::args.num_procs])
                                                          for k in range(args.num_procs)]) for r in rr],
                      key=lambda r: r["index"])
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                                text=True).stdout.strip())
    out_dir = pathlib.Path(os.environ["DG_DATASETS"]) / "dp" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    checks = {"n": len(rows), "success_end": sum(r["success_end"] for r in rows),
              "final_state_max_abs_diff": max(r["final_state_max_abs_diff"] for r in rows),
              "label_source": sorted({r["label_source"] for r in rows}),
              "replay_vs_cache_max_abs_diff": ({k: max(r["cache_diff"][k] for r in rows) for k in rows[0]["cache_diff"]}
                                               if all(r["cache_diff"] is not None for r in rows) else None)}
    env_info = mj["env_info"]
    for lab in LABELS:
        spec = LABELS[lab]
        path = out_dir / f"n{args.n}.h5"
        with h5py.File(path, "w") as f:
            for i, r in enumerate(rows):
                g = f.create_group(f"traj_{i}")
                g.create_dataset("obs", data=r["obs"])
                g.create_dataset("actions", data=r["labels"][lab].astype(np.float32))
        kw = {k: v for k, v in env_info["env_kwargs"].items() if k not in ("obs_mode", "control_mode", "sim_backend")}
        meta = {"env_info": {"env_id": env_info["env_id"], "max_episode_steps": env_info["max_episode_steps"],
                             "env_kwargs": dict(kw, control_mode=spec["control_mode"], obs_mode="state")},
                "labels": lab, "label_fields": list(spec["fields"]), "action_dim": spec["dim"],
                "obs_dim": int(rows[0]["obs"].shape[1]), "source": {"master": args.master, "name": args.name,
                                                                    "source_control_mode": env_info["env_kwargs"]["control_mode"]},
                "code_commit": commit, "dirty": dirty, "checks": checks,
                "episodes": [{"index": r["index"], "seed": r["seed"], "episode_id": r["episode_id"], "T": r["T"],
                              "object": r["object"], "reset_kwargs": r["reset_kwargs"]} for r in rows],
                "wall_s": round(time.time() - t0, 1)}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=1))
        print(path, json.dumps(checks))


if __name__ == "__main__":
    main()
