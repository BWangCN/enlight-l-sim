#!/usr/bin/env python3
"""Gallery collector for S1, S2, S3, S4, I1 and I2: the test evaluation of a Diffusion Policy run, repeated exactly as the
training script ran it at its end (datagen/dp/train_state.py and train_rgbd.py: the final EMA weights saved in
$DG_RUNS/dp/<exp>/final.pt, the test seeds 20,000,000-20,000,199, 10 CPU evaluation environments built by
datagen/dp/common.py make_env_thunk in an AsyncVectorEnv, evaluate_seeds), with the per-step log of
datagen/gallery/wrapper.py inside every evaluation environment. Nothing is trained.

The random state. The policy samples its action chunks by denoising Gaussian noise drawn from the default CUDA
generator, and the training script did not re-seed it before the test: the test's noise is what training and the four
(image runs: two) validations left. This script re-creates that generator state without training: after
torch.manual_seed(seed), as the training script, it makes the same sequence of CUDA random draws: per training
iteration the draws of compute_loss (torch.randn (batch, pred_horizon, act_dim), then torch.randint (batch,)), and at
each validation the draws of the validation's get_action calls (made with the trained agent on zero observations: the
draws do not depend on the values). The CUDA generator's offset advances by an amount that depends only on the shape
of each draw, so the test then sees the same noise as in the original test. Checked per episode against the original test rows
(success_once, success at the end, first success step); a mismatch is reported, not hidden.

Writes $DG/gallery/data/<run>.npz, <run>_states.npy, <run>.json (as collect_ppo.py), from the per-episode files the
workers wrote under $DG/gallery/data/<run>_eps/.
Usage: source env.sh && taskset -c $DATAGEN_CPUS $DG_PY datagen/gallery/collect_dp.py --run S3
With --dump-rgb-seeds S... --out DIR (I1, I2): the same evaluation, written to DIR instead of $DG/gallery/data/, and the
policy images of those seeds' episodes saved there too (datagen/gallery/received_vs_rerendered.py compares them with the
gallery's re-rendered images). The gallery's own data are not touched.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import pathlib
import random
import shutil
import time
import types

import numpy as np
import torch


def dry_run_rng(a: dict, agent, act_dim: int, T: int, dummy_obs, device) -> dict:
    """Advance the default CUDA generator as training and validation did (module docstring)."""
    B, ph = int(a["batch_size"]), int(a["pred_horizon"])
    n_val_batches = math.ceil(int(a["num_val_episodes"]) / int(a["num_eval_envs"]))
    q = math.ceil(T / int(a["act_horizon"]))
    n_val = 0
    t0 = time.time()
    for it in range(int(a["total_iters"])):
        torch.randn((B, ph, act_dim), device=device)
        torch.randint(0, 100, (B,), device=device)
        if it > 0 and it % int(a["eval_freq"]) == 0:
            n_val += 1
            for _ in range(n_val_batches * q):
                agent.get_action(dummy_obs())
    torch.cuda.synchronize()
    return {"iterations": int(a["total_iters"]), "validations": n_val, "queries_per_validation": n_val_batches * q,
            "wall_s": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--no-rng-replay", action="store_true", help="diagnostic: skip the generator reconstruction")
    ap.add_argument("--dump-rgb-seeds", nargs="*", type=int, default=[], help="save these episodes' policy images")
    ap.add_argument("--out", help="write everything here instead of $DG/gallery/data (required with --dump-rgb-seeds)")
    args = ap.parse_args()

    import gymnasium as gym

    from datagen.dp.common import LABELS, Normalizer, bowl_objects, evaluate_seeds, make_env_thunk
    from datagen.generators.common import git_commit
    from datagen.gallery.runs import RUNS, data_dir, logs
    from datagen.gallery.steplog import stack_episodes
    from datagen.gallery.wrapper import StepLogWrapper

    R = RUNS[args.run]
    exp = R["exp"]
    rgb = bool(R.get("rgb"))
    r3 = json.loads((logs() / "dp" / f"{exp}.json").read_text())
    a = r3["args"]
    run_dir = pathlib.Path(os.environ["DG_RUNS"]) / "dp" / exp
    ck = torch.load(run_dir / "final.pt", map_location="cpu", weights_only=False)
    meta = json.loads(pathlib.Path(a["demo_path"]).with_suffix(".json").read_text())
    env_info, labels = meta["env_info"], meta["labels"]
    assert labels == r3["labels"] == ck["labels"]
    norm = Normalizer(np.asarray(ck["normalizer"]["lo"]), np.asarray(ck["normalizer"]["hi"]))
    assert norm.to_dict() == r3["normalizer"]
    T = int(env_info["max_episode_steps"])

    # as the training script: seeding first
    random.seed(a["seed"])
    np.random.seed(a["seed"])
    torch.manual_seed(a["seed"])
    torch.backends.cudnn.deterministic = a["torch_deterministic"]
    device = torch.device("cuda")

    out = data_dir()
    if args.dump_rgb_seeds or args.out:
        assert args.out and pathlib.Path(args.out).resolve() != data_dir().resolve(), "--out: not the gallery's data"
        out = pathlib.Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
    ep_dir = out / f"{args.run}_eps"
    if ep_dir.exists():
        shutil.rmtree(ep_dir)
    ep_dir.mkdir(parents=True)
    env_kwargs = {k: v for k, v in env_info["env_kwargs"].items() if k != "control_mode"}
    env_kwargs.update(obs_mode="rgb" if rgb else "state", reward_mode="sparse", max_episode_steps=T)
    logw = functools.partial(StepLogWrapper, out_dir=str(ep_dir), T=T, hash_rgb=rgb,
                             dump_rgb_seeds=tuple(args.dump_rgb_seeds))
    if rgb:
        from datagen.dp.rgb import STATE_DIM, EnlightRGBObs
        from datagen.dp.train_rgbd import Agent

        wrappers = (functools.partial(EnlightRGBObs, factor=a["image_downsample"]), logw)
    else:
        from datagen.dp.train_state import Agent

        wrappers = (logw,)
    thunk = make_env_thunk(env_info["env_id"], env_kwargs, labels, norm, a["obs_horizon"], obs_wrappers=wrappers)
    envs = gym.vector.AsyncVectorEnv([thunk for _ in range(a["num_eval_envs"])], context="forkserver")
    reset_options = dict(meta["episodes"][0]["reset_kwargs"].get("options") or {})
    assert reset_options == r3["reset_options"], (reset_options, r3["reset_options"])
    objects_fn = bowl_objects if env_info["env_id"] == "EnlightPutInBowl-v1" else None
    ns = types.SimpleNamespace(**a)
    n_env = int(a["num_eval_envs"])
    if rgb:
        space = envs.single_observation_space
        act_dim = int(LABELS[labels]["dim"])
        channels = int(space["rgb"].shape[-1])
        agent = Agent(act_dim, STATE_DIM, channels, ns).to(device)

        def to_obs(obs):
            return {"rgb": torch.as_tensor(obs["rgb"], device=device),
                    "state": torch.as_tensor(obs["state"], dtype=torch.float32, device=device)}

        def dummy_obs():
            return {"rgb": torch.zeros((n_env,) + tuple(space["rgb"].shape), dtype=torch.uint8, device=device),
                    "state": torch.zeros((n_env,) + tuple(space["state"].shape), dtype=torch.float32, device=device)}
    else:
        agent = Agent(envs, ns).to(device)
        act_dim = int(envs.single_action_space.shape[0])
        to_obs = None
        shp = tuple(envs.single_observation_space.shape)

        def dummy_obs():
            return torch.zeros((n_env,) + shp, dtype=torch.float32, device=device)
    agent.load_state_dict(ck["ema_agent"])
    agent.eval()
    rng = {"skipped": True}
    if not args.no_rng_replay:
        rng = dry_run_rng(a, agent, act_dim, T, dummy_obs, device)
    print(json.dumps({"rng_replay": rng}), flush=True)

    t0 = time.time()
    seeds = [int(a["test_seed0"]) + i for i in range(int(a["num_test_episodes"]))]
    rows = evaluate_seeds(agent, envs, seeds, T, device, reset_options, to_obs=to_obs, objects_fn=objects_fn)
    wall = time.time() - t0
    envs.close()

    eps = []
    for s in seeds:
        with np.load(ep_dir / f"ep_{s}.npz") as z:
            eps.append({k: z[k] for k in z.files})
    layout = json.loads(str(eps[0]["layout_json"]))
    for e in eps:
        assert json.loads(str(e.pop("layout_json"))) == layout
    arr = stack_episodes(eps)
    states = arr.pop("state")
    arr["seed"] = np.array(seeds, dtype=np.int64)
    np.savez_compressed(out / f"{args.run}.npz", **arr)
    np.save(out / f"{args.run}_states.npy", states)
    r3rows = {r["seed"]: r for r in r3["test_rows"]}
    cmp = {"n": len(rows), "success_once_equal": 0, "success_at_end_equal": 0, "first_success_equal": 0,
           "log_equals_rows": 0, "mismatch_seeds": []}
    for j, r in enumerate(rows):
        rr = r3rows[r["seed"]]
        L = int(arr["length"][j])
        lg_once = bool(arr["success"][j, :L].any())
        cmp["log_equals_rows"] += (lg_once == r["success_once"]) and (bool(arr["success"][j, L - 1]) == r["success_at_end"])
        cmp["success_once_equal"] += r["success_once"] == rr["success_once"]
        cmp["success_at_end_equal"] += r["success_at_end"] == rr["success_at_end"]
        cmp["first_success_equal"] += r["first_success_step"] == rr["first_success_step"]
        if (r["success_once"], r["success_at_end"], r["first_success_step"]) != (
                rr["success_once"], rr["success_at_end"], rr["first_success_step"]):
            cmp["mismatch_seeds"].append(r["seed"])
    res = {"run": args.run, "definition": R, "exp": exp, "env_id": env_info["env_id"], "env_kwargs": env_kwargs,
           "labels": labels, "T": T, "n": len(rows), "layout": layout,
           "rng_replay": rng, "wall_s": round(wall, 1), "git": git_commit(), "original_json": f"dp/{exp}.json",
           "original": {k: r3["test"][k] for k in ("success_once", "success_at_end", "n")},
           "this_run": {"success_once": float(np.mean([r["success_once"] for r in rows])),
                        "success_at_end": float(np.mean([r["success_at_end"] for r in rows]))},
           "comparison": cmp, "rows": rows}
    (out / f"{args.run}.json").write_text(json.dumps(res, indent=1))
    for f in ep_dir.glob("rgb_*.npy"):  # dumped policy images, kept beside the outputs
        shutil.move(str(f), str(out / f"{args.run}_{f.name}"))
    shutil.rmtree(ep_dir)
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "layout")}, indent=1))


if __name__ == "__main__":
    main()
