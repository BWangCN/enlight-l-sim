"""Image-based Diffusion Policy: the observation of the image policies and its data.

Observation (the same in training and in the evaluation environments, computed by the same functions):
  rgb   (C=6, h, w) uint8: the exterior and the wrist camera, IMAGE_SIZE 320x180 downsampled by --image-downsample
        (area mean over f x f blocks, rounded half up; f = 2 gives 160x90), stacked along the channels as the
        ManiSkill baseline stacks its cameras (FlattenRGBDObservationWrapper);
  state (24,) float32: the dataset's observation.state (datagen/dataset/layout.py) without the quaternion columns,
        whose sign flips around the tool-down orientation: tcp_9d (xyz + the first two rotation rows), pad gap,
        7 joint positions, 7 joint velocities. No privileged object state.
Training data: the labels of a datagen/dp/make_data.py file (the same labels, normaliser and episodes as the
state-based runs) and, per episode, the images and the robot state of the render cache ($DG_DATASETS/cache/<set>/ep_<index>.npz, datagen/dataset/render_cache.py). The cache's own labels are
recomputed with the dataset code (build_rows) and compared with the make_data labels.
Evaluation: EnlightRGBObs renders both cameras in the evaluation environment and reads the robot state with the
functions render_cache.py uses (datagen/tests/test_dp_rgbd.py checks it against the cache).
"""

from __future__ import annotations

import json
import os
import pathlib

import numpy as np

from datagen.dp.common import LABELS
from datagen.dataset.layout import ACTION_SLICES, STATE_SLICES, build_rows, state_all

CAMERAS = ("exterior", "wrist")
STATE_KEYS = ("tcp_9d", "gripper_gap", "joint_position", "joint_velocity")
STATE_COLS = np.concatenate([np.arange(*STATE_SLICES[k]) for k in STATE_KEYS])
STATE_DIM = len(STATE_COLS)  # 24


def downsample(img: np.ndarray, f: int) -> np.ndarray:
    """(..., H, W, C) uint8 -> (..., H/f, W/f, C) uint8: mean of each f x f block, rounded half up."""
    if f == 1:
        return np.asarray(img, dtype=np.uint8)
    *lead, H, W, C = img.shape
    assert H % f == 0 and W % f == 0, (H, W, f)
    a = np.asarray(img).reshape(*lead, H // f, f, W // f, f, C).astype(np.uint32)
    return ((a.sum(axis=(-4, -2)) + (f * f) // 2) // (f * f)).astype(np.uint8)


def proprio(c: dict) -> np.ndarray:
    """(N, 24) float32 from N recorded robot states: c has tcp_pose (N, 7), gripper_gap (N,), joint_position and
    joint_velocity (N, 7), as in the render cache."""
    return state_all(c)[:, STATE_COLS].astype(np.float32)


try:
    import gymnasium as gym

    class EnlightRGBObs(gym.ObservationWrapper):
        """Evaluation observation {"rgb": (1, h, w, 6) uint8, "state": (1, 24) float32} of a CPU-backend task env
        created with obs_mode="rgb": the cameras of the env's own observation, the robot state read as
        render_cache.py reads it."""

        def __init__(self, env, factor: int = 2):
            self.base_env = env.unwrapped
            super().__init__(env)
            self.factor = int(factor)
            self.base_env.update_obs_space(self.observation(self.base_env._init_raw_obs))

        def observation(self, observation):
            import torch
            from mani_skill.utils import common

            u = self.base_env
            imgs = [downsample(common.to_numpy(observation["sensor_data"][c]["rgb"]), self.factor) for c in CAMERAS]
            c = {"tcp_pose": common.to_numpy(u.agent.tcp_pose7_base()).astype(np.float64).reshape(-1, 7),
                 "gripper_gap": common.to_numpy(u.agent.gripper_width).astype(np.float64).reshape(-1),
                 "joint_position": common.to_numpy(u.agent.arm_qpos).astype(np.float64).reshape(-1, 7),
                 "joint_velocity": common.to_numpy(u.agent.arm_qvel).astype(np.float64).reshape(-1, 7)}
            return {"rgb": torch.from_numpy(np.ascontiguousarray(np.concatenate(imgs, axis=-1))),
                    "state": torch.from_numpy(proprio(c))}
except ImportError:  # numpy-only users of this module
    pass


def cache_dir(name: str) -> pathlib.Path:
    return pathlib.Path(os.environ["DG_DATASETS"]) / "cache" / name


def load_rgb_demos(demo_path: str, meta: dict, factor: int, num_traj: int | None = None) -> dict:
    """The episodes of a make_data.py file with their render-cache images and robot states.
    Returns frames rgb (F, 6, h, w) uint8 and state (F, 24) float32 (F = sum of T+1), the labels (sum of T, A)
    float32 un-normalised, the lengths T, and the checks (seeds, label agreement)."""
    import h5py

    cdir = cache_dir(meta["source"]["name"])
    eps = meta["episodes"][:num_traj] if num_traj else meta["episodes"]
    fields = LABELS[meta["labels"]]["fields"]
    rgb, state, acts, lens = [], [], [], []
    label_diff = 0.0
    with h5py.File(demo_path, "r") as f:
        for i, e in enumerate(eps):
            a = f[f"traj_{i}"]["actions"][()]
            z = np.load(cdir / f"ep_{e['index']:06d}.npz")
            m = json.loads(str(z["meta"]))
            T = len(a)
            if m["seed"] != e["seed"] or T != e["T"] or len(z["cmd_joint_target"]) != T:
                raise ValueError(f"episode {i}: cache {cdir} index {e['index']} does not match the demo file")
            c = {k: z[k] for k in ("tcp_pose", "gripper_gap", "joint_position", "joint_velocity", "cmd_joint_target",
                                   "cmd_gripper_gap", "cmd_tcp_pose")}
            _, action = build_rows(c)
            lab = np.concatenate([action[:, slice(*ACTION_SLICES[k])] for k in fields], axis=1)
            label_diff = max(label_diff, float(np.abs(lab.astype(np.float64) - a.astype(np.float64)).max()))
            im = np.concatenate([downsample(z[cam], factor) for cam in CAMERAS], axis=-1)  # (T+1, h, w, 6)
            assert len(im) == T + 1
            rgb.append(np.ascontiguousarray(im.transpose(0, 3, 1, 2)))
            state.append(proprio(c))
            acts.append(a.astype(np.float32))
            lens.append(T)
    return {"rgb": np.concatenate(rgb), "state": np.concatenate(state), "actions": acts, "lens": np.array(lens),
            "checks": {"episodes": len(lens), "frames": int(sum(lens) + len(lens)), "cache": str(cdir),
                       "labels_vs_cache_max_abs_diff": label_diff}}


class Batcher:
    """The slices of the ManiSkill Diffusion Policy dataset (train.py / train_rgbd.py: pad_before = obs_horizon - 1,
    pad_after = pred_horizon - obs_horizon), gathered by index arithmetic: observations before the start repeat
    frame 0; actions before the start repeat action 0, after the end the last action (absolute control modes,
    as datagen/dp/train_state.py). Sampling without replacement within an epoch, as RandomSampler + BatchSampler
    (drop_last) + IterationBasedBatchSampler."""

    def __init__(self, lens, obs_horizon: int, pred_horizon: int, device, seed: int):
        import torch

        lens = np.asarray(lens, dtype=np.int64)
        traj, start = [], []
        for ti, L in enumerate(lens):
            s = np.arange(-(obs_horizon - 1), L - obs_horizon)
            traj.append(np.full(len(s), ti))
            start.append(s)
        self.device = device
        self.traj = torch.as_tensor(np.concatenate(traj), device=device)
        self.start = torch.as_tensor(np.concatenate(start), device=device)
        self.lens = torch.as_tensor(lens, device=device)
        self.obs_off = torch.as_tensor(np.concatenate([[0], np.cumsum(lens + 1)[:-1]]), device=device)
        self.act_off = torch.as_tensor(np.concatenate([[0], np.cumsum(lens)[:-1]]), device=device)
        self.ar_obs = torch.arange(obs_horizon, device=device)
        self.ar_act = torch.arange(pred_horizon, device=device)
        self.n = len(self.traj)
        self.gen = torch.Generator(device="cpu").manual_seed(seed)

    def indices(self, idx):
        """(obs frame indices (B, obs_horizon), action indices (B, pred_horizon)) of the slices idx."""
        import torch

        t, s = self.traj[idx], self.start[idx]
        oi = (s[:, None] + self.ar_obs[None]).clamp(min=0) + self.obs_off[t][:, None]
        ai = torch.minimum((s[:, None] + self.ar_act[None]).clamp(min=0), (self.lens[t] - 1)[:, None])
        return oi, ai + self.act_off[t][:, None]

    def epochs(self, batch_size: int, iterations: int):
        import torch

        done = 0
        while True:
            perm = torch.randperm(self.n, generator=self.gen).to(self.device)
            for k in range(0, self.n - batch_size + 1, batch_size):
                yield perm[k:k + batch_size]
                done += 1
                if done >= iterations:
                    return
