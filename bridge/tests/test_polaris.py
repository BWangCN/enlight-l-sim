"""pi05_droid_jointpos_polaris wrapper: request = pi05_droid's (both use openpi's DroidInputs;
test_policies.py checks pi05_droid's against openpi's examples/droid/main.py), native_chunk executes absolute joint
targets unclipped with the gripper binarised at 0.5, and the label round trip through the server's transforms is the
identity within float32."""

from __future__ import annotations

import os
import pathlib

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from bridge.policies import pi05_droid
from bridge.policies import pi05_droid_jointpos_polaris as P
from bridge.policies.common import DroidObs

CKPT = pathlib.Path(os.environ["OPENPI_DATA_HOME"]) / P.CHECKPOINT_SUBDIR


def _obs(rng, g=0.3):
    ext = rng.integers(0, 256, (180, 320, 3), dtype=np.uint8)
    wrist = rng.integers(0, 256, (180, 320, 3), dtype=np.uint8)
    cart = np.r_[rng.uniform(0.3, 0.7, 3), R.random(random_state=1).as_euler("xyz")]
    return DroidObs(ext, wrist, rng.uniform(-1, 1, 7), cart, g, "put the marker in the pot")


def test_request_equals_pi05_droid():
    rng = np.random.default_rng(1)
    obs = _obs(rng)
    a, b = P.build_request(obs), pi05_droid.build_request(obs)
    assert set(a) == set(b)
    for k in a:
        if isinstance(a[k], np.ndarray):
            assert a[k].dtype == b[k].dtype and a[k].shape == b[k].shape
            np.testing.assert_array_equal(a[k], b[k])
        else:
            assert a[k] == b[k]


def test_native_chunk_absolute_targets_not_clipped():
    raw = np.zeros((15, 8))
    raw[:, :7] = np.linspace(-2.5, 2.5, 7)  # absolute joint targets beyond [-1, 1]
    raw[:, 7] = np.linspace(0.0, 1.0, 15)
    ch = P.native_chunk({"actions": raw})
    assert ch["joint_position"].shape == (8, 7) and ch["gripper"].shape == (8,)
    np.testing.assert_array_equal(ch["joint_position"], raw[:8, :7])
    np.testing.assert_array_equal(ch["gripper"], (raw[:8, 7] > 0.5).astype(float))
    with pytest.raises(ValueError):
        P.native_chunk({"actions": np.zeros((10, 8))})


@pytest.mark.skipif(not (CKPT / "assets/droid/norm_stats.json").exists(), reason="polaris checkpoint assets not available")
def test_label_round_trip_identity_within_float32():
    norm = P.load_norm_stats(CKPT)
    rng = np.random.default_rng(2)
    for _ in range(20):
        state = np.r_[rng.uniform(-2.0, 2.0, 7), rng.uniform(0, 1)]
        label = np.c_[state[:7] + np.cumsum(rng.normal(0, 0.02, (15, 7)), axis=0), rng.uniform(0, 1, 15)]
        view = P.server_view_of_labels(label, state, norm)
        assert np.abs(view[:, :7] - label[:, :7]).max() < 1e-5
        assert np.abs(view[:, 7] - label[:, 7]).max() < 1e-5
