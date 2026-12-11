#!/usr/bin/env python3
"""Why the policy images re-rendered from saved states (the image check of datagen/gallery/render.py for I1 and I2) need
not be bit-identical to the images the policy received: a controlled measurement, no policy involved.

In a CPU environment built as the run's evaluation built it (the run's env id, options and control mode, obs_mode rgb,
the evaluation's image wrapper datagen/dp/rgb.py EnlightRGBObs), with seeded random actions:
  phase 1: N steps; after each, A = the policy image returned by env.step (rendered after the physics step), and the
           simulator state is saved (get_state_dict);
  phase 2: as datagen/gallery/render.py does, the same reset again (reconfigured: the scene is rebuilt), then each
           saved state is restored in order (set_state_dict) and B = the policy image rendered from it.
Prints per step whether A and B are identical, how many pixels differ and by how much, and how far the restored link
poses (finger pads, tool) are from the post-step ones; writes $DG_LOGS/gallery/restore_render_<run>_<seed>.json.
Usage: $DG_PY datagen/gallery/restore_render_check.py --run I1 --seed 20000000 --steps 40
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="I1")
    ap.add_argument("--seed", type=int, default=20000000)
    ap.add_argument("--steps", type=int, default=40)
    a = ap.parse_args()
    import gymnasium as gym
    import torch
    from mani_skill.utils import common

    import mani_skill.envs  # noqa: F401

    import datagen.tasks  # noqa: F401
    from datagen.dp.common import LABELS
    from datagen.dp.rgb import EnlightRGBObs
    from datagen.gallery.runs import data_dir

    meta = json.loads((data_dir() / f"{a.run}.json").read_text())
    kw = dict(meta["env_kwargs"])
    kw.update(obs_mode="rgb", sim_backend="physx_cpu", control_mode=LABELS[meta["labels"]]["control_mode"])
    env = EnlightRGBObs(gym.make(meta["env_id"], **kw), factor=2)
    u = env.unwrapped
    env.reset(seed=a.seed, options=dict(reconfigure=True))
    rng = np.random.default_rng(0)
    from datagen.gallery.steplog import flatten_state, unflatten_state

    # phase 1: step, render (A, as the policy received it) and save the state after every step
    imgs_a, states, poses_a = [], [], []
    for t in range(1, a.steps + 1):
        act = torch.as_tensor(rng.uniform(-1, 1, env.action_space.shape) * 0.3, dtype=torch.float32)
        obs, *_ = env.step(act)
        imgs_a.append(common.to_numpy(obs["rgb"])[0].copy())
        vec, layout = flatten_state(u.get_state_dict())
        states.append(vec[0])
        poses_a.append(np.concatenate([common.to_numpy(l.pose.p)[0] for l in
                                       (u.agent.finger1_link, u.agent.finger2_link, u.agent.tcp)]))
    # phase 2 (as datagen/gallery/render.py): the same reset again, then restore every saved state in order, render (B)
    env.reset(seed=a.seed, options=dict(reconfigure=True))
    rows = []
    for t in range(1, a.steps + 1):
        u.set_state_dict(unflatten_state(states[t - 1], layout))
        img_b = common.to_numpy(env.observation(u.get_obs())["rgb"])[0]
        pb = np.concatenate([common.to_numpy(l.pose.p)[0] for l in (u.agent.finger1_link, u.agent.finger2_link, u.agent.tcp)])
        d = np.abs(imgs_a[t - 1].astype(int) - img_b.astype(int))
        ys, xs = np.nonzero(d.max(-1))
        cam_px = d.reshape(d.shape[0], d.shape[1], -1, 3).max(-1)  # (90, 160, 2): one value per camera pixel
        rows.append({"t": t, "identical": bool((d == 0).all()), "pixels_differing": int((cam_px > 0).sum()),
                     "max_level_diff": int(d.max()), "link_pose_diff_m": float(np.abs(poses_a[t - 1] - pb).max()),
                     "camera_of_first_diff": ("exterior" if d[..., :3].any() else "wrist") if len(ys) else "",
                     "bbox": [int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())] if len(ys) else []})
    env.close()
    n_px = 90 * 160 * 2
    summ = {"run": a.run, "seed": a.seed, "steps": len(rows), "identical_steps": sum(r["identical"] for r in rows),
            "max_pixels_differing": max(r["pixels_differing"] for r in rows), "pixels_per_image": n_px,
            "max_level_diff": max(r["max_level_diff"] for r in rows),
            "max_link_pose_diff_m": max(r["link_pose_diff_m"] for r in rows)}
    print(json.dumps(summ))
    for r in rows[:10]:
        print(json.dumps(r))
    out = pathlib.Path(os.environ["DG_LOGS"]) / "gallery" / f"restore_render_{a.run}_{a.seed}.json"
    out.write_text(json.dumps({"summary": summ, "steps": rows}, indent=1))
    print(out.name)


if __name__ == "__main__":
    main()
