"""Access to the converted DROID sample (droid_100 RLDS -> npz, see bridge/scripts/convert_droid_rlds.py)."""

from __future__ import annotations

import functools
import io
import json
import os
import pathlib

import numpy as np

from bridge.policies.common import DroidObs

CAMS = ("exterior_image_1_left", "exterior_image_2_left", "wrist_image_left")


def default_root() -> pathlib.Path:
    return pathlib.Path(os.environ["DATA_ROOT"]) / "datasets/droid_100_npz"


@functools.lru_cache(maxsize=4)
def load_index(root: str | None = None) -> dict:
    root = pathlib.Path(root) if root else default_root()
    return json.loads((root / "index.json").read_text())


class DroidEpisode:
    def __init__(self, meta: dict, root: str | pathlib.Path | None = None):
        self.root = pathlib.Path(root) if root else default_root()
        self.meta = meta
        self.index = meta["index"]
        self.length = meta["length"]
        self.prompt = meta["language_instruction"]
        d = np.load(self.root / meta["file"])
        self.joint_position = d["obs_joint_position"]
        self.cartesian_position = d["obs_cartesian_position"]
        self.gripper_position = d["obs_gripper_position"][:, 0]
        self.act_joint_velocity = d["act_joint_velocity"]
        self.act_joint_position = d["act_joint_position"]
        self.act_gripper_position = d["act_gripper_position"][:, 0]
        self.act_cartesian_position = d["act_cartesian_position"]
        self.act_cartesian_velocity = d["act_cartesian_velocity"]
        self.action = d["action"]
        self._img = {c: (d[f"img_{c}_buf"], d[f"img_{c}_off"]) for c in CAMS}
        tf_path = self.root / "frames_tf" / meta["file"]
        self._tf = None
        if tf_path.exists():
            f = np.load(tf_path)
            self._tf = {"t": {int(t): i for i, t in enumerate(f["t"])}, **{c: f[c] for c in CAMS}}

    def jpeg(self, cam: str, t: int) -> bytes:
        buf, off = self._img[cam]
        return buf[off[t] : off[t + 1]].tobytes()

    def image(self, cam: str, t: int, decoder: str = "tf") -> np.ndarray:
        """RGB uint8 (180, 320, 3). decoder="tf" uses the TF-decoded cache (identical to the training
        pipelines' decoding) and fails if the frame is not cached; "pil" decodes the JPEG with PIL."""
        if decoder == "tf":
            if self._tf is None or t not in self._tf["t"]:
                raise KeyError(f"episode {self.index} t={t} not in frames_tf cache (run decode_eval_frames.py)")
            return self._tf[cam][self._tf["t"][t]]
        from PIL import Image

        return np.asarray(Image.open(io.BytesIO(self.jpeg(cam, t))).convert("RGB"))

    def obs(self, t: int, exterior: str = "exterior_image_1_left", decoder: str = "tf") -> DroidObs:
        return DroidObs(
            exterior_rgb=self.image(exterior, t, decoder),
            wrist_rgb=self.image("wrist_image_left", t, decoder),
            joint_position=self.joint_position[t].copy(),
            cartesian_position=self.cartesian_position[t].copy(),
            gripper_position=float(self.gripper_position[t]),
            prompt=self.prompt,
        )


def language_episodes(root: str | None = None) -> list[DroidEpisode]:
    idx = load_index(str(root) if root else None)
    return [DroidEpisode(e, root) for e in idx["episodes"] if e["has_language"]]


def all_episodes(root: str | None = None) -> list[DroidEpisode]:
    idx = load_index(str(root) if root else None)
    return [DroidEpisode(e, root) for e in idx["episodes"]]
