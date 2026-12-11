#!/usr/bin/env python3
"""I1/I2: the policy images the gallery's clips show (re-rendered from the saved states) against the images the policy
actually received, pixel by pixel.

Inputs:
  - $DG/gallery/data/<run>.npz and <run>_states.npy: the gallery's collection (the md5 of every received image, and the
    states the clips were rendered from);
  - $DG/gallery/rgb_dump/: the same evaluation run again by datagen/gallery/collect_dp.py --dump-rgb-seeds (the
    selected seeds' received images saved, rgb_dump/<run>_rgb_<seed>.npy, and its own md5 log, rgb_dump/<run>.npz).
Checks, per selected episode and frame:
  1. the dumped image has the md5 the re-run logged (the dump is the image the policy received);
  2. the re-run's md5 equals the gallery run's md5 (the received images are the same in both runs);
  3. the image re-rendered from the gallery's saved state, exactly as datagen/gallery/render.py does it (reset with the
     seed, reconfigured; set_state_dict; the evaluation's image wrapper), against the dumped image: identical or not,
     how many of the 28,800 camera pixels (two 160 x 90 images, stacked as 6 channels) differ, and by how much (0-255).
Writes $DG_LOGS/gallery/received_vs_rerendered.json and prints a summary per run.
Usage: $DG_PY datagen/gallery/received_vs_rerendered.py --runs I1 I2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib

import numpy as np


def md5(a: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=["I1", "I2"])
    a = ap.parse_args()

    import gymnasium as gym

    import mani_skill.envs  # noqa: F401
    from mani_skill.utils import common

    import datagen.tasks  # noqa: F401
    from datagen.dp.common import LABELS
    from datagen.dp.rgb import EnlightRGBObs
    from datagen.gallery.runs import data_dir
    from datagen.gallery.steplog import unflatten_state

    dump = data_dir().parent / "rgb_dump"
    out = {}
    for run in a.runs:
        meta = json.loads((data_dir() / f"{run}.json").read_text())
        z = np.load(data_dir() / f"{run}.npz")
        z2 = np.load(dump / f"{run}.npz")
        states = np.load(data_dir() / f"{run}_states.npy", mmap_mode="r")
        kw = dict(meta["env_kwargs"])
        kw.update(obs_mode="rgb", sim_backend="physx_cpu", control_mode=LABELS[meta["labels"]]["control_mode"])
        env = EnlightRGBObs(gym.make(meta["env_id"], **kw), factor=2)
        u = env.unwrapped
        eps = []
        for f in sorted(dump.glob(f"{run}_rgb_*.npy")):
            seed = int(f.stem.split("_")[-1])
            rgb = np.load(f)  # (L+1, 1, 90, 160, 6) uint8, as the policy received it
            j = int(np.flatnonzero(z["seed"] == seed)[0])
            j2 = int(np.flatnonzero(z2["seed"] == seed)[0])
            L = int(z["length"][j])
            assert rgb.shape[0] == L + 1, (rgb.shape, L)
            env.reset(seed=seed, options=dict(reconfigure=True))
            rows = []
            for t in range(L + 1):
                h = md5(rgb[t])
                u.set_state_dict(unflatten_state(np.asarray(states[j, t]), meta["layout"]))
                re = common.to_numpy(env.observation(u.get_obs())["rgb"])
                d = np.abs(re.astype(int).reshape(rgb[t].shape) - rgb[t].astype(int))
                px = d.reshape(-1, 3).max(-1)  # one value per camera pixel (6 channels = 2 cameras x RGB)
                cam = (d.reshape(-1, 2, 3).max(-1) > 0).sum(0)  # differing pixels per camera (exterior, wrist)
                rows.append({"t": t, "dump_md5_is_logged_md5": h == str(z2["obs_md5"][j2, t]),
                             "rerun_md5_is_gallery_md5": str(z2["obs_md5"][j2, t]) == str(z["obs_md5"][j, t]),
                             "rerendered_identical": bool((d == 0).all()), "pixels_differing": int((px > 0).sum()),
                             "pixels_exterior": int(cam[0]), "pixels_wrist": int(cam[1]),
                             "pixels_over_1_level": int((px > 1).sum()), "pixels_over_10_levels": int((px > 10).sum()),
                             "max_level_diff": int(d.max())})
            eps.append({"seed": seed, "frames": L + 1,
                        "dump_md5_is_logged_md5": sum(r["dump_md5_is_logged_md5"] for r in rows),
                        "rerun_md5_is_gallery_md5": sum(r["rerun_md5_is_gallery_md5"] for r in rows),
                        "rerendered_identical": sum(r["rerendered_identical"] for r in rows),
                        "max_pixels_differing": max(r["pixels_differing"] for r in rows),
                        "mean_pixels_differing": float(np.mean([r["pixels_differing"] for r in rows])),
                        "max_level_diff": max(r["max_level_diff"] for r in rows),
                        "pixels_differing_total": sum(r["pixels_differing"] for r in rows),
                        "pixels_over_1_level_total": sum(r["pixels_over_1_level"] for r in rows),
                        "pixels_wrist_total": sum(r["pixels_wrist"] for r in rows),
                        "max_pixels_over_1_level": max(r["pixels_over_1_level"] for r in rows),
                        "max_pixels_over_10_levels": max(r["pixels_over_10_levels"] for r in rows),
                        "pixels_per_frame": int(rgb[0].size // 3)})
        env.close()
        summ = {k: sum(e[k] for e in eps) for k in ("frames", "dump_md5_is_logged_md5", "rerun_md5_is_gallery_md5",
                                                    "rerendered_identical")}
        tot = sum(e["pixels_differing_total"] for e in eps)
        over1 = sum(e["pixels_over_1_level_total"] for e in eps)
        summ.update(episodes=len(eps), max_pixels_differing=max(e["max_pixels_differing"] for e in eps),
                    max_level_diff=max(e["max_level_diff"] for e in eps),
                    differing_pixels_total=tot, differing_pixels_by_1_level=tot - over1,
                    share_of_differing_in_wrist_image=round(sum(e["pixels_wrist_total"] for e in eps) / max(tot, 1), 4),
                    share_of_differing_by_1_level=round((tot - over1) / max(tot, 1), 4),
                    max_pixels_over_1_level=max(e["max_pixels_over_1_level"] for e in eps),
                    max_pixels_over_10_levels=max(e["max_pixels_over_10_levels"] for e in eps),
                    pixels_per_frame=eps[0]["pixels_per_frame"])
        out[run] = {"summary": summ, "episodes": eps}
        print(run, json.dumps(summ))
    p = pathlib.Path(os.environ["DG_LOGS"]) / "gallery" / "received_vs_rerendered.json"
    p.write_text(json.dumps(out, indent=1))
    print(p.name)


if __name__ == "__main__":
    main()
