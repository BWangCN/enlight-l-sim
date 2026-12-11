#!/usr/bin/env python3
"""Render cache. For the first --n kept episodes (by seed) of a master recording, replay every
recorded simulator state (exact state replay, CPU backend, datagen/generators/replay.py), render both cameras
and read the robot's state in the bridge's conventions; take the commands from the recording. One compressed
npz per episode, in seed order: $DG_DATASETS/cache/<name>/ep_<index>.npz, with
  exterior, wrist            (T+1, H, W, 3) uint8, frame t rendered from the state after t steps
  tcp_pose                   (T+1, 7) [x, y, z, qw, qx, qy, qz], base frame (agent.tcp_pose7_base, qw >= 0)
  gripper_gap                (T+1,)   measured pad gap, m (agent.gripper_width)
  joint_position / _velocity (T+1, 7) arm joints, rad, rad/s
  cmd_joint_target           (T, 7)   the PD set-point commanded at step t: the action in pd_joint_pos
                                      (analytical generator), the IK target logged at roll-out time (RL)
  cmd_gripper_gap            (T,)     commanded pad gap (the gripper controller's gap_command after step t)
  cmd_tcp_pose               (T, 7)   forward kinematics of cmd_joint_target (logged at roll-out time)
  reward, success            (T,)     after step t (from the recording)
  meta                       JSON string: per-episode metadata (generator, task, object, seed, code commit,
                                      success, length, cameras, control rate, instruction, source)
Usage: source env.sh && taskset -c $DATAGEN_CPUS $DG_PY datagen/dataset/render_cache.py \
           --master $DG_TRAJ/analytical/EnlightPutInBowl-v1/bowl_L2.h5 --name analytical_bowl_L2 --n 1000
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import time

import numpy as np


def select(master_json: dict, n: int) -> list[dict]:
    eps = sorted([e for e in master_json["episodes"] if e.get("success")], key=lambda e: e["seed"])
    if len(eps) < n:
        raise SystemExit(f"only {len(eps)} kept episodes, {n} requested")
    return eps[:n]


def episode_meta(ep: dict, master: str) -> dict:
    keep = ("generator", "task", "level", "object", "object_id", "seed", "code_commit", "control_hz", "instruction",
            "instruction_idx", "cameras", "image_size_wh", "length", "success", "params", "drawer_size_whd",
            "init_opening", "policy_checkpoint", "smoothness")
    m = {k: ep[k] for k in keep if k in ep}
    m["source"] = {"master": master, "traj": f"traj_{ep['episode_id']}", "episode_id": ep["episode_id"],
                   "reset_kwargs": ep["reset_kwargs"]}
    return m


def worker(args, jobs: list[tuple[int, dict]], proc: int) -> list[dict]:
    import h5py
    import torch

    torch.set_num_threads(1)
    from mani_skill.utils import common

    from datagen.generators.replay import load_states, make_env, reset_like, state_at

    master_json = json.loads(pathlib.Path(args.master).with_suffix(".json").read_text())
    env = make_env(master_json["env_info"], obs_mode="rgb")
    u = env.unwrapped
    out_dir = pathlib.Path(os.environ["DG_DATASETS"]) / "cache" / args.name
    rows = []
    with h5py.File(args.master, "r") as f:
        for idx, ep in jobs:
            t0 = time.time()
            traj = f[f"traj_{ep['episode_id']}"]
            T = len(traj["actions"])
            states = load_states(traj)
            reset_like(env, ep)
            cams = {"exterior": [], "wrist": []}
            tcp, gap, q, qd = [], [], [], []
            for t in range(T + 1):
                u.set_state_dict(state_at(states, t))
                obs = u.get_obs()
                for c in cams:
                    cams[c].append(common.to_numpy(obs["sensor_data"][c]["rgb"][0]))
                tcp.append(common.to_numpy(u.agent.tcp_pose7_base()[0]))
                gap.append(float(common.to_numpy(u.agent.gripper_width)[0]))
                q.append(common.to_numpy(u.agent.arm_qpos[0]))
                qd.append(common.to_numpy(u.agent.arm_qvel[0]))
            ex = traj["extras"]
            if "cmd_joint_target" in ex:  # RL roll-out (datagen/rl/rollout.py)
                cmd_q = ex["cmd_joint_target"][()]
            else:  # analytical generator: pd_joint_pos, the action is the joint target
                assert master_json["env_info"]["env_kwargs"]["control_mode"] == "pd_joint_pos"
                cmd_q = traj["actions"][()][:, :7]
            cmd_gap = traj["env_states"]["controller"]["gripper"]["gap_command"][()][1:]
            if "cmd_gap" in ex:
                assert np.allclose(ex["cmd_gap"][()], cmd_gap, atol=1e-6)
            meta = episode_meta(ep, args.master)
            np.savez_compressed(
                out_dir / f"ep_{idx:06d}.npz",
                exterior=np.stack(cams["exterior"]).astype(np.uint8), wrist=np.stack(cams["wrist"]).astype(np.uint8),
                tcp_pose=np.array(tcp, np.float64), gripper_gap=np.array(gap, np.float64),
                joint_position=np.array(q, np.float64), joint_velocity=np.array(qd, np.float64),
                cmd_joint_target=np.asarray(cmd_q, np.float64), cmd_gripper_gap=np.asarray(cmd_gap, np.float64),
                cmd_tcp_pose=ex["cmd_tcp_pose"][()].astype(np.float64),
                reward=traj["rewards"][()].astype(np.float32), success=traj["success"][()].astype(bool),
                meta=json.dumps(meta))
            rows.append({"index": idx, "seed": ep["seed"], "T": T, "wall_s": round(time.time() - t0, 2)})
            print(json.dumps(rows[-1]), flush=True)
    env.close()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--num-procs", type=int, default=6)
    ap.add_argument("--only", default=None, help="a:b, render only these dataset indices (tests)")
    args = ap.parse_args()
    master_json = json.loads(pathlib.Path(args.master).with_suffix(".json").read_text())
    eps = select(master_json, args.n)
    jobs = list(enumerate(eps))
    if args.only:
        a, b = (int(x) for x in args.only.split(":"))
        jobs = jobs[a:b]
    out_dir = pathlib.Path(os.environ["DG_DATASETS"]) / "cache" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    chunks = [jobs[i :: args.num_procs] for i in range(args.num_procs)]
    with mp.get_context("spawn").Pool(args.num_procs) as pool:
        rows = sorted([r for rr in pool.starmap(worker, [(args, c, i) for i, c in enumerate(chunks) if c]) for r in rr],
                      key=lambda r: r["index"])
    s = {"master": args.master, "name": args.name, "n": len(rows), "frames": int(sum(r["T"] for r in rows)),
         "seeds": [eps[0]["seed"], eps[-1]["seed"]], "wall_s": round(time.time() - t0, 1),
         "index": [{"index": i, "seed": e["seed"], "episode_id": e["episode_id"]} for i, e in jobs]}
    (out_dir / "cache_index.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({k: v for k, v in s.items() if k != "index"}))


if __name__ == "__main__":
    main()
