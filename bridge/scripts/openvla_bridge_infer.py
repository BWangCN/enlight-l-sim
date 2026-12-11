#!/usr/bin/env python3
"""openvla-7b responses on the BridgeData V2 sample, through the loopback server
(bridge/policies/servers/serve_openvla_7b.sh).

For every episode of the extracted sample with a language instruction (bridge/scripts/bridge_v2_extract.py) and every
labelled step t (1..T-2), the request is built by bridge/policies/openvla_7b.build_request from image_0[t] (the stored
camera frame, 256 x 256, standing in for the robot camera's full_image) and the episode's instruction, and sent to
POST /act with unnorm_key bridge_orig.
Variants (the corruptions of bridge/scripts/openvla_bridge_eval.py); `none` on every labelled step, the others on
every 3rd labelled step (t = 1, 4, 7, ...):
  bgr           colour channels reversed;
  rot180        image rotated by 180 deg;
  wrong_prompt  the instruction of another episode (the first language episode after it in file order, wrapping
                around, whose instruction differs);
  train_image   control: the image exactly as openvla's training pipeline produced it (decode_and_resize, no second
                JPEG round trip, image_0_train224), sent in place of the client's.
Writes $OUT/<variant>.npz (k, t, action (N, 7), seconds per call) and $OUT/<variant>.json (counts, timing, server).
A variant whose .npz exists is skipped (resume).
Usage (openvla environment, server running):
    CUDA_VISIBLE_DEVICES= $DATA_ROOT/envs/openvla/bin/python -m bridge.scripts.openvla_bridge_infer --port 8003 \
        --episodes $DATA_ROOT/eval/openvla_bridge/episodes --out $DATA_ROOT/eval/openvla_bridge/responses
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

from bridge.policies import openvla_7b as V

VARIANTS = ("none", "bgr", "rot180", "wrong_prompt", "train_image")
STRIDE = 3


def load_episodes(root: pathlib.Path) -> list[dict]:
    index = json.loads((root / "index.json").read_text())
    eps = []
    for rec in index["episodes"]:
        if rec["language"]:
            eps.append({"k": rec["k"], "language": rec["language"], "file": root / f"ep_{rec['k']:04d}.npz",
                        "T": rec["T"]})
    return eps


def wrong_prompts(eps: list[dict]) -> dict[int, str]:
    out = {}
    for i, e in enumerate(eps):
        j = (i + 1) % len(eps)
        while eps[j]["language"].strip().lower() == e["language"].strip().lower():
            j = (j + 1) % len(eps)
        out[e["k"]] = eps[j]["language"]
    return out


def request(variant: str, d, t: int, lang: str, other: str) -> dict:
    img = d["image_0"][t]
    if variant == "bgr":
        return V.build_request(np.ascontiguousarray(img[..., ::-1]), lang)
    if variant == "rot180":
        return V.build_request(np.ascontiguousarray(img[::-1, ::-1]), lang)
    if variant == "wrong_prompt":
        return V.build_request(img, other)
    req = V.build_request(img, lang)
    if variant == "train_image":
        req["image"] = d["image_0_train224"][t]
    return req


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8003)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    args = ap.parse_args()
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    eps = load_episodes(pathlib.Path(args.episodes))
    other = wrong_prompts(eps)
    for variant in args.variants:
        if (out / f"{variant}.npz").exists():
            print(f"{variant}: exists, skipped", flush=True)
            continue
        ks, ts, acts, secs = [], [], [], []
        t0 = time.time()
        for e in eps:
            d = np.load(e["file"])
            steps = range(1, e["T"] - 1) if variant == "none" else range(1, e["T"] - 1, STRIDE)
            for t in steps:
                req = request(variant, d, t, e["language"], other[e["k"]])
                c0 = time.time()
                a = V.query(req, args.port)
                secs.append(time.time() - c0)
                assert a.shape == (7,), a.shape
                ks.append(e["k"]), ts.append(t), acts.append(a)
            print(json.dumps({"variant": variant, "episode": e["k"], "calls": len(ks),
                              "elapsed_s": round(time.time() - t0, 1)}), flush=True)
        np.savez(out / f"{variant}.npz", k=np.array(ks), t=np.array(ts), action=np.array(acts), seconds=np.array(secs))
        meta = {"variant": variant, "calls": len(ks), "episodes": len(set(ks)), "stride": 1 if variant == "none" else STRIDE,
                "seconds_per_call_median": float(np.median(secs)), "wall_s": round(time.time() - t0, 1),
                "port": args.port, "wrong_prompt_map": other if variant == "wrong_prompt" else None}
        (out / f"{variant}.json").write_text(json.dumps(meta, indent=1))
        print(json.dumps({k: v for k, v in meta.items() if k != "wrong_prompt_map"}), flush=True)


if __name__ == "__main__":
    main()
