#!/usr/bin/env python3
"""Convert the official DROID RLDS sample (droid_100) into one .npz per episode + an index JSON.

Runs in the small `droid_data` environment (tensorflow-cpu 2.15.0 + tensorflow-datasets 4.9.9, the same
versions openpi's `rlds` group pins for reading DROID). It is a separate environment because
openpi's `rlds` group, as locked at 215abfb, installs both `tensorflow` and `tensorflow-cpu` 2.15.0 into the
same site-packages, which breaks `import tensorflow` (undefined symbol cudaGetErrorString).

Images are kept as the original JPEG bytes from the TFRecords (no re-encoding). The script also checks,
for the first frame of each camera of each episode, that decoding the bytes with PIL (used by the bridge
at evaluation time) gives exactly the same pixels as ``tf.io.decode_jpeg`` (used by the training
pipelines); the maximum absolute difference is written to the index.

Usage (droid_data env: uv venv --python 3.11; uv pip install tensorflow-cpu==2.15.0 tensorflow-datasets==4.9.9 "tensorflow-metadata<1.16" "numpy<2" pillow):
    python bridge/scripts/convert_droid_rlds.py --rlds $DATA_ROOT/datasets/droid_100/1.0.0 \
        --out $DATA_ROOT/datasets/droid_100_npz
"""

from __future__ import annotations

import argparse
import io
import json
import pathlib
import re

import numpy as np

CAMS = ("exterior_image_1_left", "exterior_image_2_left", "wrist_image_left")
OBS_KEYS = ("cartesian_position", "gripper_position", "joint_position")
ACT_KEYS = (
    "cartesian_position",
    "cartesian_velocity",
    "gripper_position",
    "gripper_velocity",
    "joint_position",
    "joint_velocity",
)


def main() -> None:
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    import tensorflow_datasets as tfds
    from PIL import Image

    ap = argparse.ArgumentParser()
    ap.add_argument("--rlds", required=True, help="directory with dataset_info.json (…/droid_100/1.0.0)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    builder = tfds.builder_from_directory(a.rlds)
    decoders = {"steps": {"observation": {c: tfds.decode.SkipDecoding() for c in CAMS}}}
    ds = builder.as_dataset(split="train", decoders=decoders, shuffle_files=False)

    index = {
        "source": str(a.rlds),
        "builder_name": builder.info.name,
        "version": str(builder.info.version),
        "num_episodes_reported": builder.info.splits["train"].num_examples,
        "episodes": [],
    }
    for ep_idx, ep in enumerate(ds):
        # RLDS: "steps" is a nested tf.data.Dataset; batch all steps of the episode into one dict
        steps = next(iter(tfds.as_numpy(ep["steps"].batch(100_000))))
        ep = {"episode_metadata": {k: v.numpy() for k, v in ep["episode_metadata"].items()}}
        T = len(steps["is_first"])
        arrays = {}
        for k in OBS_KEYS:
            arrays[f"obs_{k}"] = np.asarray(steps["observation"][k], dtype=np.float64)
        for k in ACT_KEYS:
            arrays[f"act_{k}"] = np.asarray(steps["action_dict"][k], dtype=np.float64)
        arrays["action"] = np.asarray(steps["action"], dtype=np.float64)
        for k in ("is_first", "is_last", "is_terminal"):
            arrays[k] = np.asarray(steps[k], dtype=bool)
        arrays["reward"] = np.asarray(steps["reward"], dtype=np.float32)
        decode_check = {}
        for c in CAMS:
            blobs = [bytes(b) for b in steps["observation"][c]]
            offs = np.zeros(T + 1, dtype=np.int64)
            offs[1:] = np.cumsum([len(b) for b in blobs])
            arrays[f"img_{c}_buf"] = np.frombuffer(b"".join(blobs), dtype=np.uint8)
            arrays[f"img_{c}_off"] = offs
            tf_img = tf.io.decode_jpeg(blobs[0], channels=3).numpy()
            pil_img = np.asarray(Image.open(io.BytesIO(blobs[0])).convert("RGB"))
            decode_check[c] = {
                "shape": list(tf_img.shape),
                "max_abs_diff_tf_vs_pil": int(np.abs(tf_img.astype(int) - pil_img.astype(int)).max()),
            }
        langs = [steps[k][0].decode() for k in ("language_instruction", "language_instruction_2", "language_instruction_3")]
        meta = ep["episode_metadata"]
        file_path = meta["file_path"].decode()
        fname = f"ep_{ep_idx:03d}.npz"
        np.savez(out / fname, **arrays)
        index["episodes"].append(
            {
                "index": ep_idx,
                "file": fname,
                "length": T,
                "file_path": file_path,
                "recording_folderpath": meta["recording_folderpath"].decode(),
                "success_in_path": bool(re.fullmatch(r".*success.*", file_path)),
                "language_instruction": langs[0],
                "language_instruction_2": langs[1],
                "language_instruction_3": langs[2],
                "has_language": any(len(l.strip()) > 0 for l in langs),
                "jpeg_decode_check": decode_check,
            }
        )
        print(ep_idx, T, repr(langs[0])[:70], flush=True)
    (out / "index.json").write_text(json.dumps(index, indent=1))
    print("episodes:", len(index["episodes"]), "with language:", sum(e["has_language"] for e in index["episodes"]))


if __name__ == "__main__":
    main()
