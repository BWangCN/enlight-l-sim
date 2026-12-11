"""A gym wrapper that keeps the gallery's per-step log (datagen/gallery/steplog.py) of a single CPU environment and
changes nothing it passes on: observations, rewards, flags, infos and actions go through untouched.

Used inside the evaluation environments of the Diffusion Policy runs (as one of make_env_thunk's obs_wrappers, so it
runs in the vector env's worker processes) and around the analytical generator's environment. With `T`, an episode is
written to <out_dir>/ep_<seed>.npz when it reaches T steps; otherwise the caller calls finish(). With `hash_rgb`, the
md5 of the policy's image observation (the 'rgb' entry of the observation this wrapper receives) is logged per step, so
that the clips' policy views can be checked against what the policy saw. With `dump_rgb_seeds`, the policy images
themselves of those seeds' episodes are also saved, to <out_dir>/rgb_<seed>.npy (for that check only)."""

from __future__ import annotations

import hashlib
import json
import pathlib

import gymnasium as gym
import numpy as np

from datagen.gallery.steplog import StepLog


def obs_hash(obs) -> str:
    x = obs["rgb"]
    a = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def _rgb(obs) -> np.ndarray:
    """The policy image exactly as obs_hash hashes it."""
    x = obs["rgb"]
    return np.ascontiguousarray(x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x))


class StepLogWrapper(gym.Wrapper):
    def __init__(self, env, out_dir: str | None = None, T: int | None = None, hash_rgb: bool = False,
                 dump_rgb_seeds: tuple = ()):
        super().__init__(env)
        self.dump_rgb_seeds = {int(x) for x in dump_rgb_seeds}
        self.rgb: list | None = None
        self.out_dir = pathlib.Path(out_dir) if out_dir else None
        self.T = T
        self.hash_rgb = hash_rgb
        self.log = None
        self.seed = None
        self.hashes: list[str] = []

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        u = self.env.unwrapped
        self.log = StepLog(u)
        self.log.start(u)
        self.seed = seed
        self.hashes = [obs_hash(obs)] if self.hash_rgb else []
        self.rgb = [_rgb(obs)] if seed is not None and int(seed) in self.dump_rgb_seeds else None
        self.written = False
        return obs, info

    def step(self, action):
        obs, rew, term, trunc, info = self.env.step(action)
        self.log.record(self.env.unwrapped, info)
        if self.hash_rgb:
            self.hashes.append(obs_hash(obs))
        if self.rgb is not None:
            self.rgb.append(_rgb(obs))
        if self.T is not None and len(self.log.steps) >= self.T and not self.written:
            self.finish()
        return obs, rew, term, trunc, info

    def episode(self) -> dict:
        ep = self.log.episode(0)
        ep["layout_json"] = np.array(json.dumps(self.log.layout))
        if self.hash_rgb:
            ep["obs_md5"] = np.array(self.hashes)
        return ep

    def finish(self) -> dict:
        ep = self.episode()
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            np.savez(self.out_dir / f"ep_{int(self.seed)}.npz", **ep)
            if self.rgb is not None:
                np.save(self.out_dir / f"rgb_{int(self.seed)}.npy", np.stack(self.rgb))
        self.written = True
        return ep
