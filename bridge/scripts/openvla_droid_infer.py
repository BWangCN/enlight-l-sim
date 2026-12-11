#!/usr/bin/env python3
"""openvla-7b responses on the tip-space windows of droid_100 (the openvla row of bridge/scripts/tip_space.py),
OUTSIDE its home domain (BridgeData V2).

Windows: exactly those of bridge/scripts/tip_space.py (the open-loop windows of the 46 language episodes,
$DATA_ROOT/eval/openloop/pi05_droid/none/responses.npz, restricted to t >= 1 and t + 8 <= T - 1).
Request per window, as openvla's BridgeData V2 client builds it (bridge/policies/openvla_7b.build_request): the DROID
exterior_image_1_left frame at t (180 x 320 RGB, the TF-decoded cache of droid_data, as for pi05_droid and lap_3b;
the client's resize squeezes it to 224 x 224 like any non-square camera) and the episode's instruction, unnorm_key
bridge_orig. One call per window: openvla returns a single 5 Hz step.
Writes $DATA_ROOT/eval/tip_space/openvla_droid/responses.npz (episode, t, actions (N, 7), seconds) and meta.json.
Usage (openvla environment, server running):
    CUDA_VISIBLE_DEVICES= $DATA_ROOT/envs/openvla/bin/python -m bridge.scripts.openvla_droid_infer --port 8003
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import time

import numpy as np

from bridge.policies import droid_data
from bridge.policies import openvla_7b as V

K = 8  # tip_space.K: the windows every tip-space row can use
CAMERA = "exterior_image_1_left"
DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])
OUT = DATA_ROOT / "eval/tip_space/openvla_droid"


def windows(eps: dict) -> tuple[np.ndarray, np.ndarray]:
    r = np.load(DATA_ROOT / "eval/openloop/pi05_droid/none/responses.npz")
    E, T = r["episode"].astype(int), r["t"].astype(int)
    keep = np.array([t >= 1 and t + K <= eps[e].length - 1 for e, t in zip(E, T)])
    return E[keep], T[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8003)
    args = ap.parse_args()
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    if (OUT / "responses.npz").exists():
        print("exists, skipped:", OUT / "responses.npz")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    eps = {ep.index: ep for ep in droid_data.language_episodes()}
    E, T = windows(eps)
    acts, secs = [], []
    t0 = time.time()
    for n, (e, t) in enumerate(zip(E, T)):
        req = V.build_request(eps[e].image(CAMERA, int(t)), eps[e].prompt)
        c0 = time.time()
        a = V.query(req, args.port)
        secs.append(time.time() - c0)
        assert a.shape == (7,), a.shape
        acts.append(a)
        if (n + 1) % 50 == 0:
            print(json.dumps({"calls": n + 1, "of": len(E), "elapsed_s": round(time.time() - t0, 1)}), flush=True)
    np.savez(OUT / "responses.npz", episode=E, t=T, actions=np.array(acts), seconds=np.array(secs))
    meta = {"windows": int(len(E)), "episodes": int(len(set(E.tolist()))), "camera": CAMERA, "unnorm_key": V.UNNORM_KEY,
            "seconds_per_call_median": float(np.median(secs)), "wall_s": round(time.time() - t0, 1), "port": args.port,
            "git": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "note": "outside openvla's home domain: the actions are read with Bridge's statistics (bridge_orig). DROID "
                    "itself was in openvla's training mix for the first 70% of training (prismatic/conf/vla.py, "
                    "oxe_magic_soup_plus with droid 0.06; the final stage, oxe_magic_soup_plus_minus, has no droid), so "
                    "these episodes are probably part of its training data, under DROID's own action statistics"}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
