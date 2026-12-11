#!/usr/bin/env python3
"""Save the exact image arrays our wrappers send to each policy server as PNG files, for a human colour check.

    python -m bridge.scripts.save_model_inputs --episode 21 --t 0 --out <dir>

The window defaults to episode 21 ("Put the orange rubber duck into the pot"): an orange object makes a
red/blue swap obvious. For every model, both images come from that model's ``build_request``:
  * pi05_droid: observation/exterior_image_1_left, observation/wrist_image_left;
  * lap_3b:     base_0_rgb, left_wrist_0_rgb (rotated 180 deg, as in LAP training).
PNG is lossless, so each file holds exactly the uint8 array of the request. This is checked by reading
every file back. A JSON file records shapes, sha256 hashes of the raw array bytes, the window, and the
reasoning for the channel order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib

import numpy as np
from PIL import Image

from bridge.policies import droid_data, lap_3b, pi05_droid

CHANNEL_ORDER_REASONING = (
    "DROID RLDS stores every camera frame as a JPEG-encoded tfds Image feature. JPEG decoders, including "
    "tf.io.decode_jpeg used by both training pipelines, return RGB, and our frames are decoded the same way "
    "(frames_tf cache). Both reference clients receive BGRA frames from the ZED SDK and convert them with "
    "[..., :3][..., ::-1] (BGR -> RGB) before sending (openpi examples/droid/main.py; LAP "
    "scripts/real_robot/shared.py _process_camera_image, used by droid_main.py). That conversion only makes "
    "sense if the training frames are RGB. "
    "Therefore the arrays must be RGB, which is what our wrappers send. bridge.policies.common.zed_bgra_to_rgb is "
    "the same BGRA -> RGB conversion for ZED frames (bridge/tests/test_policies.py::test_zed_bgra_to_rgb)."
)


def _sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, default=21, help="DROID episode index (language episodes only)")
    ap.add_argument("--t", type=int, default=0, help="timestep (must be in the frames_tf cache: a multiple of 15)")
    ap.add_argument("--out", default=str(pathlib.Path(os.environ["DATA_ROOT"]) / "eval/openloop/model_inputs"))
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ep = {e.index: e for e in droid_data.language_episodes()}[a.episode]
    obs = ep.obs(a.t, decoder="tf")
    reqs = {
        "pi05_droid": (pi05_droid.build_request(obs),
                       {"exterior": "observation/exterior_image_1_left", "wrist": "observation/wrist_image_left"}),
        "lap_3b": (lap_3b.build_request(obs)["observation"], {"exterior": "base_0_rgb", "wrist": "left_wrist_0_rgb"}),
    }
    meta = {"episode": a.episode, "t": a.t, "prompt": ep.prompt, "source": "TF-decoded DROID RLDS JPEG (frames_tf)",
            "channel_order": "RGB", "reasoning": CHANNEL_ORDER_REASONING, "files": {}}
    for model, (req, keys) in reqs.items():
        for cam, key in keys.items():
            arr = np.asarray(req[key])
            name = f"{model}_{cam}.png"
            Image.fromarray(arr, mode="RGB").save(out / name)
            back = np.asarray(Image.open(out / name))
            assert back.dtype == arr.dtype and np.array_equal(back, arr), f"PNG round trip changed {name}"
            meta["files"][name] = {"request_key": key, "shape": list(arr.shape), "dtype": str(arr.dtype),
                                   "sha256_raw": _sha(arr), "png_roundtrip_identical": True,
                                   "mean_rgb": [float(x) for x in arr.reshape(-1, 3).mean(0)]}
    (out / "model_inputs.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
