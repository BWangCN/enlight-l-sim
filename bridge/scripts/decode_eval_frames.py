#!/usr/bin/env python3
"""Decode the camera frames needed by the open-loop evaluation with TensorFlow (droid_data env).

Both training pipelines decode DROID JPEGs with TensorFlow (openpi droid_rlds_dataset.py:
``tf.io.decode_image(..., dtype=tf.uint8)``; LAP image_utils.py: ``tf.io.decode_image(..., channels=3,
dtype=tf.uint8)``). PIL decodes the same bytes slightly differently (the converter's check found a max
absolute difference of 21 grey levels), so the evaluation uses TF-decoded frames to replicate training.

For every episode with a language instruction and every timestep t % stride == 0, all three cameras are
decoded and stored in <npz_dir>/frames_tf/ep_XXX.npz as uint8 arrays (N, 180, 320, 3), together with the
timesteps. Mean/max PIL-vs-TF differences over these frames are written to frames_tf/decode_stats.json.
"""

from __future__ import annotations

import argparse
import io
import json
import pathlib

import numpy as np

CAMS = ("exterior_image_1_left", "exterior_image_2_left", "wrist_image_left")


def main() -> None:
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    from PIL import Image

    ap = argparse.ArgumentParser()
    ap.add_argument("--npz_dir", required=True)
    ap.add_argument("--stride", type=int, default=15)
    ap.add_argument("--extra_steps", type=int, default=0, help="also decode t+1..t+extra for viewer demos")
    a = ap.parse_args()
    root = pathlib.Path(a.npz_dir)
    out = root / "frames_tf"
    out.mkdir(exist_ok=True)
    index = json.loads((root / "index.json").read_text())
    diffs = {c: [] for c in CAMS}
    maxd = {c: 0 for c in CAMS}
    for e in index["episodes"]:
        if not e["has_language"]:
            continue
        d = np.load(root / e["file"])
        T = e["length"]
        ts = sorted({t + k for t in range(0, T, a.stride) for k in range(a.extra_steps + 1) if t + k < T})
        arrays = {"t": np.array(ts)}
        for c in CAMS:
            buf, off = d[f"img_{c}_buf"], d[f"img_{c}_off"]
            imgs = []
            for t in ts:
                b = buf[off[t] : off[t + 1]].tobytes()
                im = tf.io.decode_image(b, channels=3, expand_animations=False, dtype=tf.uint8).numpy()
                pil = np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))
                dd = np.abs(im.astype(np.int16) - pil.astype(np.int16))
                diffs[c].append(float(dd.mean()))
                maxd[c] = max(maxd[c], int(dd.max()))
                imgs.append(im)
            arrays[c] = np.stack(imgs)
        np.savez(out / e["file"], **arrays)
        print(e["index"], len(ts), flush=True)
    stats = {c: {"mean_abs_diff_pil_vs_tf": float(np.mean(diffs[c])), "max_abs_diff_pil_vs_tf": maxd[c],
                 "n_frames": len(diffs[c])} for c in CAMS}
    (out / "decode_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
