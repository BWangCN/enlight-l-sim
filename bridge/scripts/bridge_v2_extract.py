#!/usr/bin/env python3
"""The BridgeData V2 sample as numpy arrays, with openvla's own training labels (no model involved).

Reads the first --n episodes of split "val" from the shards fetched by bridge/scripts/fetch_bridge_v2_sample.py
(file order, no shuffle) with dlimp's DLataset.from_rlds, as openvla's make_dataset_from_rlds does (openvla@c8f03f4,
prismatic/vla/datasets/rlds/dataset.py; make_dataset_from_rlds itself reads the whole split, which the sample does
not have). Then, per episode, eagerly and unchanged:
  - labels: openvla's registered standardize function for "bridge_orig" (OXE_STANDARDIZATION_TRANSFORMS, i.e.
    bridge_orig_dataset_transform with binarize_gripper_actions and relabel_bridge_actions), then the float32 cast of
    make_dataset_from_rlds' restructure. dlimp's _frame_index goes through the same slicing, so every label carries
    the original step index it belongs to (checked: label i belongs to step i + 1);
  - training image: openvla's frame transform decode_and_resize (obs_transforms.py) to 224 x 224 on the stored JPEG of
    image_0, the camera openvla uses ("primary" = image_0 in its OXE config).
Writes $OUT/ep_<k>.npz per episode (k = position in the split) and $OUT/index.json:
  image_0 (T, 256, 256, 3) uint8 decoded with tf.io.decode_image as openvla does; image_0_train224 (T, 224, 224, 3);
  state (T, 7) and action (T, 7) float32 as stored; label (T-2, 7) float32; label_t (T-2,) original step index;
  language (str), file_path, episode_id.
Untrusted data: run with python -I in the openvla environment (TensorFlow on the CPU only).
Usage: source env.sh && CUDA_VISIBLE_DEVICES= $DATA_ROOT/envs/openvla/bin/python -I bridge/scripts/bridge_v2_extract.py \
           --data $DATA_ROOT/datasets/bridge_v2_sample --out $DATA_ROOT/eval/openvla_bridge/episodes
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import numpy as np

OPENVLA_SRC = pathlib.Path(os.environ.get("OPENVLA_SRC") or pathlib.Path(os.environ["DATA_ROOT"]) / "third_party/openvla")
sys.path.insert(0, str(OPENVLA_SRC))

import dlimp as dl  # noqa: E402
import tensorflow as tf  # noqa: E402
import tensorflow_datasets as tfds  # noqa: E402
from prismatic.vla.datasets.rlds.obs_transforms import decode_and_resize  # noqa: E402
from prismatic.vla.datasets.rlds.oxe.configs import OXE_DATASET_CONFIGS  # noqa: E402
from prismatic.vla.datasets.rlds.oxe.transforms import OXE_STANDARDIZATION_TRANSFORMS  # noqa: E402


def copy_traj(traj: dict) -> dict:
    """bridge_orig_dataset_transform assigns into the dicts it is given: hand it fresh dicts (tensors are immutable)."""
    return {k: (dict(v) if isinstance(v, dict) else v) for k, v in traj.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="directory holding bridge_dataset/1.0.0 and manifest.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=None, help="episodes (default: all in the manifest)")
    args = ap.parse_args()
    tf.config.set_visible_devices([], "GPU")
    data = pathlib.Path(args.data)
    manifest = json.loads((data / "manifest.json").read_text())
    n = args.n or manifest["episodes"]
    out = pathlib.Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)

    standardize = OXE_STANDARDIZATION_TRANSFORMS["bridge_orig"]
    cfg = OXE_DATASET_CONFIGS["bridge_orig"]
    cam = cfg["image_obs_keys"]["primary"]
    builder = tfds.builder_from_directory(str(data / "bridge_dataset" / "1.0.0"))
    ds = dl.DLataset.from_rlds(builder, split=f"val[:{n}]", shuffle=False, num_parallel_reads=1)

    index = []
    for k, traj in enumerate(ds):
        T = int(traj["_len"][0])
        jpeg = traj["observation"][cam]
        image = np.stack([tf.io.decode_image(j, expand_animations=False, dtype=tf.uint8).numpy() for j in jpeg])
        train224 = np.stack([decode_and_resize({"image_primary": j}, (224, 224), {})["image_primary"].numpy()
                             for j in jpeg])
        std = standardize(copy_traj(traj))
        label = tf.cast(std["action"], tf.float32).numpy()
        label_t = std["_frame_index"].numpy()
        lang = traj["language_instruction"][0].numpy().decode()
        meta = {key: v[0].numpy() for key, v in traj["traj_metadata"]["episode_metadata"].items()}
        rec = {"k": k, "T": T, "language": lang, "file_path": meta["file_path"].decode(),
               "episode_id": int(meta["episode_id"]), "has_language": bool(meta["has_language"]),
               "n_labels": int(len(label)),
               "label_t_is_t_plus_1": bool(np.array_equal(label_t, np.arange(1, T - 1))),
               "languages_per_step": int(len(set(traj["language_instruction"].numpy().tolist())))}
        np.savez(out / f"ep_{k:04d}.npz", image_0=image, image_0_train224=train224,
                 state=traj["observation"]["state"].numpy(), action=traj["action"].numpy(), label=label,
                 label_t=label_t, language=np.array(lang), file_path=np.array(rec["file_path"]),
                 episode_id=np.array(rec["episode_id"]))
        index.append(rec)
        print(json.dumps(rec), flush=True)
    summary = {"source": str(data), "manifest_episodes": manifest["episodes"], "n": len(index),
               "standardize_fn": f"{standardize.__module__}.{standardize.__name__}", "camera": cam,
               "with_language": sum(r["language"] != "" for r in index),
               "frames": sum(r["T"] for r in index), "labels": sum(r["n_labels"] for r in index),
               "all_label_t_is_t_plus_1": all(r["label_t_is_t_plus_1"] for r in index), "episodes": index}
    (out / "index.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=1))


if __name__ == "__main__":
    main()
