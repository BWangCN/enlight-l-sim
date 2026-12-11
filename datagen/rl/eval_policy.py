#!/usr/bin/env python3
"""Evaluate a PPO policy (datagen/rl/ppo.py checkpoint) with the deterministic policy (the actor mean) on
fresh episodes of the GPU backend, as in training (state observations, the training control mode).

Episodes: --n episodes in rounds of --num-envs parallel environments; round k resets with the seeds
seed0 + k * num_envs + [0, num_envs) and reconfigure=True (new object or drawer unit per environment). Every
episode runs the task's full step limit without resets (an environment that succeeded keeps going);
success_once = the success predicate held at some step; also reported: success at the end, the first success
step, per object (bowl task). Wilson 95% interval for success_once. Stage diagnostics: for every boolean
per-environment flag of the task's info (is_grasped, obj_in_bowl, gripper_open, ...), the fraction of episodes
in which it was true at some step ("ever") and at the last step ("at_end"). Bowl task only:
object_left_work_area = the object is more than 0.5 m from the bowl horizontally or more than 5 cm below the table
top. The flag compares the object with the bowl, so it counts a thrown object and a thrown bowl alike;
datagen/rl/diag_work_area.py tells them apart.
Writes --out (JSON).
Usage: source env.sh && $DG_PY datagen/rl/eval_policy.py --env-id EnlightCloseDrawer-v1 \
           --checkpoint $DG_RUNS/ppo/runs/drawer_ppo/final_ckpt.pt --n 2000 --out $DG_LOGS/ppo/eval_drawer.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import numpy as np
import torch


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-id", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--env-kwargs-json", default="{}")
    ap.add_argument("--control-mode", default="pd_ee_delta_pose_envelope")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--num-envs", type=int, default=1000)
    ap.add_argument("--seed0", type=int, default=10_000_000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import gymnasium as gym

    import mani_skill.envs  # noqa: F401

    import datagen.tasks  # noqa: F401
    from datagen.rl.ppo import Agent
    from mani_skill.utils import gym_utils
    from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

    kw = dict(obs_mode="state", control_mode=args.control_mode, sim_backend="physx_cuda")
    kw.update(json.loads(args.env_kwargs_json))
    env = gym.make(args.env_id, num_envs=args.num_envs, **kw)
    # auto_reset=False: with auto-reset, ManiSkillVectorEnv resets every environment at the step limit and returns the
    # reset's info and state in place of the last step's own (they move to info['final_info'])
    env = ManiSkillVectorEnv(env, args.num_envs, auto_reset=False, ignore_terminations=True, record_metrics=True)
    T = gym_utils.find_max_episode_steps_value(env._env)
    u = env.unwrapped
    device = torch.device("cuda")
    agent = Agent(env).to(device)
    agent.load_state_dict(torch.load(args.checkpoint, map_location=device))
    agent.eval()
    rows = []
    t0 = time.time()
    rounds = int(math.ceil(args.n / args.num_envs))
    for k in range(rounds):
        seeds = [args.seed0 + k * args.num_envs + i for i in range(args.num_envs)]
        obs, _ = env.reset(seed=seeds, options=dict(reconfigure=True))
        objects = None
        if hasattr(u, "model_ids"):
            from datagen.tasks.put_in_bowl import OBJECT_NAMES

            objects = [OBJECT_NAMES[m] for m in u.model_ids]
        extra_now: dict[str, torch.Tensor] = {}
        succ_once = torch.zeros(args.num_envs, dtype=torch.bool, device=device)
        first = torch.full((args.num_envs,), -1, dtype=torch.long, device=device)
        ever: dict[str, torch.Tensor] = {}
        for t in range(T):
            with torch.no_grad():
                obs, _, _, _, info = env.step(agent.get_action(obs, deterministic=True))
            for key, v in info.items():
                if (not key.startswith("_") and isinstance(v, torch.Tensor) and v.dtype == torch.bool
                        and tuple(v.shape) == (args.num_envs,)):
                    ever[key] = ever.get(key, torch.zeros_like(v)).to(device) | v.to(device)
            if hasattr(u, "obj") and hasattr(u, "bowl"):
                op, bp = u.obj.pose.p.to(device), u.bowl.pose.p.to(device)
                far = (torch.linalg.norm(op[:, :2] - bp[:, :2], dim=1) > 0.5) | (op[:, 2] < -0.05)
                extra_now["object_left_work_area"] = far
                ever["object_left_work_area"] = ever.get("object_left_work_area", torch.zeros_like(far)) | far
            s = info["success"].to(device).bool()
            first = torch.where(s & ~succ_once, torch.full_like(first, t + 1), first)
            succ_once |= s
        end = info["success"].to(device).bool()
        for i in range(args.num_envs):
            if len(rows) >= args.n:
                break
            rows.append({"seed": seeds[i], "success_once": bool(succ_once[i]), "success_at_end": bool(end[i]),
                         "first_success_step": int(first[i]), "object": objects[i] if objects else None,
                         "ever": {key: bool(v[i]) for key, v in ever.items()},
                         "at_end": {key: bool((extra_now[key] if key in extra_now else info[key])[i]) for key in ever}})
        print(f"round {k}: success_once {succ_once.float().mean():.4f}", flush=True)
    n = len(rows)
    k_once = sum(r["success_once"] for r in rows)
    out = {"env_id": args.env_id, "env_kwargs": json.loads(args.env_kwargs_json), "control_mode": args.control_mode,
           "checkpoint": args.checkpoint, "n": n, "policy": "deterministic (actor mean)", "max_episode_steps": T,
           "success_once": k_once / n, "success_once_wilson95": wilson(k_once, n),
           "success_at_end": sum(r["success_at_end"] for r in rows) / n,
           "first_success_step_mean": float(np.mean([r["first_success_step"] for r in rows if r["success_once"]])) if k_once else None,
           "wall_s": round(time.time() - t0, 1), "seeds": [rows[0]["seed"], rows[-1]["seed"]],
           "stages_ever": {key: sum(r["ever"][key] for r in rows) / n for key in rows[0]["ever"]},
           "stages_at_end": {key: sum(r["at_end"][key] for r in rows) / n for key in rows[0]["at_end"]}}
    if rows[0]["object"] is not None:
        objs = sorted({r["object"] for r in rows})
        out["by_object"] = {o: {"n": sum(r["object"] == o for r in rows),
                                "success_once": float(np.mean([r["success_once"] for r in rows if r["object"] == o]))} for o in objs}
    out["rows"] = rows
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
