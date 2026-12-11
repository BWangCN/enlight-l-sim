"""datagen/dp/rgb.py: the image policies' observation (training data vs evaluation environment) and batches."""

from __future__ import annotations

import json
import os
import pathlib

import numpy as np
import pytest

from datagen.dp.rgb import CAMERAS, STATE_DIM, Batcher, downsample, proprio

CACHE = pathlib.Path(os.environ.get("DG_DATASETS", "/nonexistent")) / "cache" / "analytical_drawer"


def test_downsample_is_the_rounded_block_mean():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (3, 180, 320, 3), dtype=np.uint8)
    ref = np.floor(img.astype(np.float64).reshape(3, 90, 2, 160, 2, 3).mean(axis=(2, 4)) + 0.5).astype(np.uint8)
    assert np.array_equal(downsample(img, 2), ref)
    assert np.array_equal(downsample(img, 1), img)
    assert downsample(img[0], 4).shape == (45, 80, 3)


def _reference_slices(lens, obs_h, pred_h):
    """Index form of datagen/dp/train_state.py SmallDemoDataset_DiffusionPolicy (upstream slices, last-action
    padding): per slice, the frame indices of the observations and the indices of the actions."""
    out = []
    for L in lens:
        frames, acts = np.arange(L + 1), np.arange(L)
        for start in range(-(obs_h - 1), L - pred_h + (pred_h - obs_h)):
            end = start + pred_h
            o = list(frames[max(0, start):start + obs_h])
            a = list(acts[max(0, start):end])
            if start < 0:
                o = [o[0]] * (-start) + o
                a = [a[0]] * (-start) + a
            if end > L:
                a = a + [a[-1]] * (end - L)
            out.append((o, a))
    return out


@pytest.mark.parametrize("obs_h,pred_h", [(2, 16), (1, 8), (4, 16)])
def test_batcher_reproduces_the_upstream_slices(obs_h, pred_h):
    torch = pytest.importorskip("torch")
    lens = [5, 30, 17, 3 + obs_h]
    b = Batcher(lens, obs_h, pred_h, "cpu", seed=0)
    ref = _reference_slices(lens, obs_h, pred_h)
    assert b.n == len(ref)
    oi, ai = b.indices(torch.arange(b.n))
    obs_off = np.concatenate([[0], np.cumsum(np.array(lens) + 1)[:-1]])
    act_off = np.concatenate([[0], np.cumsum(lens)[:-1]])
    k = 0
    for ti, L in enumerate(lens):
        for _ in range(L - obs_h + (obs_h - 1)):
            o, a = ref[k]
            assert oi[k].tolist() == [obs_off[ti] + x for x in o]
            assert ai[k].tolist() == [act_off[ti] + x for x in a]
            k += 1
    assert k == b.n


def test_batcher_epochs_sample_without_replacement():
    pytest.importorskip("torch")
    b = Batcher([40, 25, 60], 2, 16, "cpu", seed=3)
    per_epoch = b.n // 8
    batches = list(b.epochs(8, per_epoch + 2))
    assert len(batches) == per_epoch + 2 and all(len(x) == 8 for x in batches)
    first = np.concatenate([x.numpy() for x in batches[:per_epoch]])
    assert len(set(first.tolist())) == len(first)


@pytest.mark.skipif(not (CACHE / "ep_000000.npz").exists(), reason="needs the analytical_drawer render cache")
def test_evaluation_observation_equals_the_render_cache():
    """The evaluation wrapper, at a recorded state of a cached episode (same reset, same state), gives the
    cache's images (downsampled) and robot state."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("rendering needs the GPU")
    import gymnasium as gym
    import h5py

    import mani_skill.envs  # noqa: F401

    import datagen.tasks  # noqa: F401
    from datagen.dp.rgb import EnlightRGBObs
    from datagen.generators.replay import load_states, state_at

    z = np.load(CACHE / "ep_000000.npz")
    m = json.loads(str(z["meta"]))
    master = m["source"]["master"]
    mj = json.loads(pathlib.Path(master).with_suffix(".json").read_text())
    kw = dict(mj["env_info"]["env_kwargs"])
    # as train_rgbd.py builds its evaluation environments (the label's control mode, sparse reward)
    kw.update(obs_mode="rgb", sim_backend="physx_cpu", reward_mode="sparse", control_mode="pd_joint_pos",
              max_episode_steps=mj["env_info"]["max_episode_steps"])
    env = EnlightRGBObs(gym.make(mj["env_info"]["env_id"], **kw), factor=2)
    try:
        rk = m["source"]["reset_kwargs"]
        env.reset(seed=rk["seed"], options=dict(rk.get("options") or {}))
        u = env.unwrapped
        with h5py.File(master, "r") as f:
            states = load_states(f[m["source"]["traj"]])
        T = len(z["cmd_joint_target"])
        for t in (0, T // 2, T):
            u.set_state_dict(state_at(states, t))
            o = env.observation(u.get_obs())
            assert tuple(o["rgb"].shape) == (1, 90, 160, 6) and tuple(o["state"].shape) == (1, STATE_DIM)
            want = np.concatenate([downsample(z[c][t], 2) for c in CAMERAS], axis=-1)
            got = o["rgb"][0].numpy()
            assert np.array_equal(got, want), (t, int(np.abs(got.astype(int) - want.astype(int)).max()))
            c = {k: z[k][t:t + 1] for k in ("tcp_pose", "gripper_gap", "joint_position", "joint_velocity")}
            assert np.allclose(o["state"][0].numpy(), proprio(c)[0], atol=1e-6, rtol=0)
    finally:
        env.close()
