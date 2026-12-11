#!/usr/bin/env python3
"""Computes LAP-3B training-label chunks with LAP's OWN code on the droid_100 sample.

Runs in the LAP environment ($DATA_ROOT/envs/lap). The code it calls is the LAP checkout installed there
(lap@3958d14, $DATA_ROOT/third_party/lap):
  * lap.datasets.utils.transforms.droid_dataset_transform;
  * lap.datasets.base_dataset.BaseRobotDataset.chunk_actions with action encoding EEF_POS (DROID's,
    datasets/utils/configs.py), action_horizon 16.
Both are TensorFlow graph code, the same as in training.

    $DATA_ROOT/envs/lap/bin/python -m bridge.scripts.lap_label_parity

Writes $DATA_ROOT/eval/labels/lap_labels_lapcode.npz with, for the i-th language episode of droid_100:
  ep<i>_chunks (T, 16, 7) float32, the label chunk of every step;
  ep<i>_step_action (T, 7), the per-step action that droid_dataset_transform builds before chunking;
  ep<i>_index, the episode's index in droid_100;
and $DATA_ROOT/eval/labels/lap_labels_lapcode.json (LAP commit, source locations of the two functions, TensorFlow
version). bridge/policies/labels.py's lap_label_chunks (NumPy, no TensorFlow) must equal these chunks.
bridge/scripts/tip_space.py reads the chunks for its LAP oracle row.
"""

from __future__ import annotations

import inspect
import json
import os
import pathlib
import subprocess

import numpy as np


def main() -> None:
    import tensorflow as tf
    import lap
    from lap.datasets.base_dataset import BaseRobotDataset
    from lap.datasets.utils.helpers import ActionEncoding
    from lap.datasets.utils.transforms import droid_dataset_transform

    from bridge.policies import droid_data

    lap_root = pathlib.Path(lap.__file__).resolve().parents[2]
    commit = subprocess.run(["git", "-C", str(lap_root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(lap_root), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()

    class _Self:  # chunk_actions only reads self.action_encoding
        action_encoding = ActionEncoding.EEF_POS

    out = {}
    eps = droid_data.language_episodes()
    for i, ep in enumerate(eps):
        traj = {
            "observation": {
                "cartesian_position": tf.constant(ep.cartesian_position),  # float64 as stored in RLDS
                "gripper_position": tf.constant(ep.gripper_position[:, None]),
            },
            "action_dict": {"gripper_position": tf.constant(ep.act_gripper_position[:, None])},
        }
        traj = droid_dataset_transform(traj)
        step_action = traj["action"].numpy()
        chunked = BaseRobotDataset.chunk_actions(_Self(), {"actions": traj["action"]}, action_horizon=16,
                                                 action_key="actions")
        out[f"ep{i}_chunks"] = chunked["actions"].numpy()
        out[f"ep{i}_step_action"] = step_action
        out[f"ep{i}_index"] = np.array(ep.index)

    dst = pathlib.Path(os.environ["DATA_ROOT"]) / "eval/labels"
    dst.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst / "lap_labels_lapcode.npz", **out)
    meta = {
        "lap_root": str(lap_root), "lap_commit": commit, "lap_tree_modified_files": dirty or None,
        "droid_dataset_transform": f"{inspect.getsourcefile(droid_dataset_transform)}:"
                                   f"{inspect.getsourcelines(droid_dataset_transform)[1]}",
        "chunk_actions": f"{inspect.getsourcefile(BaseRobotDataset.chunk_actions)}:"
                         f"{inspect.getsourcelines(BaseRobotDataset.chunk_actions)[1]}",
        "action_encoding": "EEF_POS", "action_horizon": 16, "n_episodes": len(eps),
        "tensorflow": tf.__version__,
    }
    (dst / "lap_labels_lapcode.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
