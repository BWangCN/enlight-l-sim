#!/usr/bin/env python3
"""Gallery collector for P1 and P2: the evaluation of a PPO checkpoint, repeated exactly as the original evaluation ran
(datagen/rl/eval_policy.py: same environment, control mode, GPU backend, 2000 seeds
from 10,000,000 in rounds of 1000 with reconfigure=True, deterministic actor mean, every episode to the step limit,
ManiSkillVectorEnv with auto_reset=False and ignore_terminations=True), with the per-step log of
datagen/gallery/steplog.py added after every step. The log only reads the simulation.

Writes $DG/gallery/data/<run>.npz (per-step arrays, padded; seeds; lengths), <run>_states.npy (simulator states,
(E, T + 1, D) float32), <run>.json (run metadata, state layout, and the per-seed comparison with the original
evaluation JSON: success_once, success at the end and first success step).
Usage: source env.sh && cd $DG_RUNS/ppo && $DG_PY $PROJECT_ROOT/datagen/gallery/collect_ppo.py --run P2
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, choices=["P1", "P2"])
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--num-envs", type=int, default=1000)
    ap.add_argument("--seed0", type=int, default=10_000_000)
    ap.add_argument("--control-mode", default="pd_ee_delta_pose_envelope")
    args = ap.parse_args()

    import gymnasium as gym

    import mani_skill.envs  # noqa: F401
    from mani_skill.utils import gym_utils
    from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

    import datagen.tasks  # noqa: F401
    from datagen.generators.common import git_commit
    from datagen.gallery.runs import RUNS, data_dir, logs
    from datagen.gallery.steplog import StepLog, stack_episodes
    from datagen.rl.ppo import Agent

    R = RUNS[args.run]
    kw = dict(obs_mode="state", control_mode=args.control_mode, sim_backend="physx_cuda")
    kw.update(R["env_kwargs"])
    env = gym.make(R["env_id"], num_envs=args.num_envs, **kw)
    env = ManiSkillVectorEnv(env, args.num_envs, auto_reset=False, ignore_terminations=True, record_metrics=True)
    T = gym_utils.find_max_episode_steps_value(env._env)
    u = env.unwrapped
    device = torch.device("cuda")
    agent = Agent(env).to(device)
    agent.load_state_dict(torch.load(R["checkpoint"], map_location=device))
    agent.eval()
    eps, seeds_all, layout = [], [], None
    t0 = time.time()
    rounds = int(math.ceil(args.n / args.num_envs))
    for k in range(rounds):
        seeds = [args.seed0 + k * args.num_envs + i for i in range(args.num_envs)]
        obs, _ = env.reset(seed=seeds, options=dict(reconfigure=True))
        log = StepLog(u)
        log.start(u)
        for t in range(T):
            with torch.no_grad():
                obs, _, _, _, info = env.step(agent.get_action(obs, deterministic=True))
            log.record(u, info)
        layout = log.layout
        for i in range(args.num_envs):
            if len(eps) >= args.n:
                break
            eps.append(log.episode(i))
            seeds_all.append(seeds[i])
        print(f"round {k}: {time.time() - t0:.0f} s", flush=True)
    arr = stack_episodes(eps)
    states = arr.pop("state")
    arr["seed"] = np.array(seeds_all, dtype=np.int64)
    out = data_dir()
    np.savez_compressed(out / f"{args.run}.npz", **arr)
    np.save(out / f"{args.run}_states.npy", states)
    # comparison with the original evaluation, per seed
    r3 = json.loads((logs() / R["eval_json"]).read_text())
    r3rows = {r["seed"]: r for r in r3["rows"]}
    succ = arr["success"]
    cmp = {"n": len(seeds_all), "success_once_equal": 0, "success_at_end_equal": 0, "first_success_equal": 0,
           "mismatch_seeds": []}
    for j, s in enumerate(seeds_all):
        L = int(arr["length"][j])
        once = bool(succ[j, :L].any())
        end = bool(succ[j, L - 1])
        first = int(np.argmax(succ[j, :L]) + 1) if once else -1
        rr = r3rows[s]
        cmp["success_once_equal"] += once == rr["success_once"]
        cmp["success_at_end_equal"] += end == rr["success_at_end"]
        cmp["first_success_equal"] += first == rr["first_success_step"]
        if once != rr["success_once"] or end != rr["success_at_end"] or first != rr["first_success_step"]:
            cmp["mismatch_seeds"].append(s)
    meta = {"run": args.run, "definition": R, "env_kwargs": kw, "T": T, "n": len(seeds_all), "layout": layout,
            "wall_s": round(time.time() - t0, 1), "git": git_commit(), "original_eval": R["eval_json"],
            "original": {k: r3[k] for k in ("success_once", "success_at_end", "n", "checkpoint")},
            "comparison": cmp}
    (out / f"{args.run}.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "layout"}, indent=1))


if __name__ == "__main__":
    main()
