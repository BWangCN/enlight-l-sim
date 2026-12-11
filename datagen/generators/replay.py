"""Replay of recorded episodes: the master of an episode is its sequence of simulator states plus
the logged commands (RecordEpisode layout, datagen/generators/common.py). Images are produced from it by exact
state replay with rendering: reset with the episode's seed and reset options (same object or drawer unit, same
camera jitter), then set every recorded state and render the sensor cameras.
"""

from __future__ import annotations

import h5py
import numpy as np

from mani_skill.utils import common


def load_states(traj: h5py.Group) -> dict:
    """Nested dict of arrays (T + 1, ...) of the recorded env states."""

    def rec(g):
        return {k: rec(v) if isinstance(v, h5py.Group) else v[()] for k, v in g.items()}

    return rec(traj["env_states"])


def state_at(states: dict, t: int) -> dict:
    """The recorded state at step t, batched (1, ...), as set_state_dict expects."""
    return _index(states, t)


def _index(d, t):
    return {k: _index(v, t) if isinstance(v, dict) else v[t : t + 1] for k, v in d.items()}


def make_env(env_info: dict, obs_mode: str = "rgb", **overrides):
    """The episode's task, CPU backend (the generators' backend), with rendering."""
    import gymnasium as gym

    import mani_skill.envs  # noqa: F401

    import datagen.tasks  # noqa: F401

    kw = dict(env_info["env_kwargs"])
    kw.update(obs_mode=obs_mode, sim_backend="physx_cpu")
    kw.update(overrides)
    return gym.make(env_info["env_id"], **kw)


def reset_like(env, ep: dict):
    rk = ep["reset_kwargs"]
    return env.reset(seed=rk.get("seed", ep["episode_seed"]), options=dict(rk.get("options") or {}))


def render_episode(env, traj: h5py.Group, ep: dict, cameras=("exterior", "wrist"), stride: int = 1) -> dict:
    """RGB frames (T + 1, H, W, 3) uint8 per camera, from the recorded states."""
    u = env.unwrapped
    reset_like(env, ep)
    states = load_states(traj)
    n = len(traj["actions"]) + 1
    frames = {c: [] for c in cameras}
    for t in range(0, n, stride):
        u.set_state_dict(state_at(states, t))
        obs = u.get_obs()
        for c in cameras:
            frames[c].append(common.to_numpy(obs["sensor_data"][c]["rgb"][0]))
    return {c: np.stack(f) for c, f in frames.items()}


def tile_videos(clips: list[np.ndarray], cols: int) -> np.ndarray:
    """Clips (T_i, H, W, 3) -> one grid video (T_max, rows * H, cols * W, 3); short clips hold their last frame."""
    T = max(len(c) for c in clips)
    H, W = clips[0].shape[1:3]
    rows = int(np.ceil(len(clips) / cols))
    out = np.zeros((T, rows * H, cols * W, 3), dtype=np.uint8)
    for i, c in enumerate(clips):
        r, k = divmod(i, cols)
        c = np.concatenate([c, np.repeat(c[-1:], T - len(c), axis=0)]) if len(c) < T else c
        out[:, r * H : (r + 1) * H, k * W : (k + 1) * W] = c
    return out
