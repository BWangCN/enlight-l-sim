"""Policy-wrapper tests: request construction against the reference clients (openpi@215abfb examples/droid/main.py,
lap@3958d14 scripts/real_robot/), the LAP response conversion against the upstream helpers (read from the LAP
checkout, not copied), and the open-loop metrics (bridge/policies/metrics.py)."""

from __future__ import annotations

import importlib.util
import os
import pathlib

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from bridge.adapters.delta_eef import response_to_droid_targets
from bridge.policies import lap_3b, metrics, pi05_droid
from bridge.policies.common import DroidObs, zed_bgra_to_rgb

LAP_HELPERS = pathlib.Path(os.environ["DATA_ROOT"]) / "third_party/lap/scripts/real_robot/helpers.py"


@pytest.fixture(scope="module")
def upstream():
    if not LAP_HELPERS.exists():
        pytest.skip("LAP checkout not available")
    module_spec = importlib.util.spec_from_file_location("lap_helpers_upstream", LAP_HELPERS)
    mod = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(mod)
    return mod


def _obs(rng, g=0.3):
    ext = rng.integers(0, 256, (180, 320, 3), dtype=np.uint8)
    wrist = rng.integers(0, 256, (180, 320, 3), dtype=np.uint8)
    cart = np.r_[rng.uniform(0.3, 0.7, 3), R.random(random_state=1).as_euler("xyz")]
    return DroidObs(ext, wrist, rng.uniform(-1, 1, 7), cart, g, "put the marker in the pot")


def test_zed_bgra_to_rgb():
    bgra = np.zeros((2, 2, 4), np.uint8)
    bgra[..., 0], bgra[..., 2], bgra[..., 3] = 10, 30, 255
    rgb = zed_bgra_to_rgb(bgra)
    assert rgb.shape == (2, 2, 3) and rgb[0, 0, 0] == 30 and rgb[0, 0, 2] == 10


def test_pi05_request_matches_reference_client():
    rng = np.random.default_rng(0)
    obs = _obs(rng)
    req = pi05_droid.build_request(obs)
    # keys and shapes of openpi@215abfb examples/droid/main.py
    assert set(req) == {"observation/exterior_image_1_left", "observation/wrist_image_left",
                        "observation/joint_position", "observation/gripper_position", "prompt"}
    assert req["observation/exterior_image_1_left"].shape == (224, 224, 3)
    assert req["observation/exterior_image_1_left"].dtype == np.uint8
    assert req["observation/gripper_position"].shape == (1,)
    # letterbox: 320x180 -> 224x126 pasted at row 49 (49 zero rows above and below); wrist NOT rotated
    img = req["observation/wrist_image_left"]
    assert np.all(img[:49] == 0) and np.all(img[-49:] == 0) and img[49:175].any()
    from openpi_client import image_tools

    np.testing.assert_array_equal(img, image_tools.resize_with_pad(obs.wrist_rgb, 224, 224))
    with pytest.raises(ValueError):
        pi05_droid.native_chunk({"actions": np.zeros((10, 8))})
    chunk = pi05_droid.native_chunk({"actions": np.full((15, 8), 1.7)})
    assert chunk["joint_velocity"].shape == (8, 7) and chunk["joint_velocity"].max() == 1.0
    assert set(np.unique(chunk["gripper"])) <= {0.0, 1.0}


def test_lap_request_matches_reference_client(upstream):
    rng = np.random.default_rng(1)
    obs = _obs(rng, g=0.8)
    req = lap_3b.build_request(obs)
    o = req["observation"]
    np.testing.assert_allclose(o["cartesian_position"][3:], upstream.euler_to_rot6d(obs.cartesian_position[3:]))
    up_grip = upstream.binarize_gripper_actions_np(upstream.invert_gripper_actions_np(np.array([obs.gripper_position])), 0.5)
    np.testing.assert_array_equal(o["gripper_position"], up_grip)
    assert o["gripper_position"][0] == 0.0  # g = 0.8 (closed) -> 0 in LAP's convention (1 = open)
    np.testing.assert_allclose(o["state"], np.r_[o["cartesian_position"], o["gripper_position"]])
    from openpi_client import image_tools

    np.testing.assert_array_equal(o["base_0_rgb"], image_tools.resize_with_pad(obs.exterior_rgb, 224, 224))
    np.testing.assert_array_equal(o["left_wrist_0_rgb"],
                                  image_tools.resize_with_pad(np.ascontiguousarray(obs.wrist_rgb[::-1, ::-1]), 224, 224))
    assert req["prompt"] == obs.prompt


@pytest.mark.parametrize("seed", range(5))
def test_lap_conversion_matches_upstream(upstream, seed):
    rng = np.random.default_rng(seed)
    curr_pos = rng.uniform(0.2, 0.7, 3)
    curr_rpy = R.random(random_state=seed).as_euler("xyz")
    g_obs = float(rng.integers(0, 2))
    chunk = np.c_[rng.normal(0, 0.05, (16, 3)), rng.normal(0, 0.1, (16, 3)), rng.uniform(0, 1, (16, 1))]
    for actions in (chunk, chunk[0, :6], chunk[0]):
        resp = {"actions": actions}
        ours = response_to_droid_targets(resp, curr_pos, curr_rpy, g_obs)
        pp = upstream.ActionChunkPostProcessor()
        # shared.py BaseEvalRunner.process_gripper_action + get_action_from_response
        grip = lambda a: 1 - g_obs if len(a) == 6 else 1 - a[..., -1]  # noqa: E731
        ref = pp.process_response(resp, curr_pos=curr_pos, curr_rpy=curr_rpy, gripper_postprocess_fn=grip,
                                  orientation_interpolator_fn=upstream.interpolate_rpy)
        ref = ref[: min(8, len(ref))]
        ref[:, -1] = (ref[:, -1] > 0.5).astype(float)  # BaseEvalRunner.binarize_gripper on each executed action
        np.testing.assert_allclose(ours, ref, atol=1e-12)


def test_lap_label_convention_roundtrip():
    """Training labels (LAP base_dataset: pos(t+k+1)-pos(t), euler_diff = R_t^T R_{t+k+1}) are inverted exactly."""
    rng = np.random.default_rng(3)
    traj_rot = R.random(17, random_state=4)
    traj_pos = rng.uniform(0.3, 0.6, (17, 3))
    labels = np.c_[traj_pos[1:] - traj_pos[0], (traj_rot[0].inv() * traj_rot[1:]).as_euler("xyz"), np.ones(16)]
    tg = response_to_droid_targets({"actions": labels}, traj_pos[0], traj_rot[0].as_euler("xyz"), 1.0)
    np.testing.assert_allclose(tg[:, :3], traj_pos[1:9], atol=1e-12)
    ang = (R.from_euler("xyz", tg[:, 3:6]).inv() * traj_rot[1:9]).magnitude()
    assert ang.max() < 1e-9
    assert np.all(tg[:, 6] == 0)  # label 1 = open -> DROID gripper 0


LAP_LABELS = pathlib.Path(os.environ["DATA_ROOT"]) / "eval/labels/lap_labels_lapcode.npz"


def test_lap_label_chunks_equal_lap_code():
    """labels.lap_label_chunks (NumPy) equals the label chunks of LAP's own TensorFlow code
    (bridge/scripts/lap_label_parity.py, lap environment) on every language episode of droid_100."""
    from bridge.policies import droid_data, labels
    if not LAP_LABELS.exists() or not (droid_data.default_root() / "index.json").exists():
        pytest.skip("needs eval/labels/lap_labels_lapcode.npz (lap_label_parity.py) and the converted droid_100")
    lapcode = np.load(LAP_LABELS)
    by_index = {int(lapcode[k]): k[: -len("_index")] for k in lapcode.files if k.endswith("_index")}
    episodes = droid_data.language_episodes()
    assert sorted(by_index) == sorted(e.index for e in episodes)
    for ep in episodes:
        ref = lapcode[f"{by_index[ep.index]}_chunks"].astype(np.float64)
        ours = labels.lap_label_chunks(ep.cartesian_position, ep.act_gripper_position, float32=True)
        assert ref.shape == ours.shape
        assert np.abs(ref[..., :3] - ours[..., :3]).max() < 1e-6
        angle = (R.from_euler("xyz", ref[..., 3:6].reshape(-1, 3)).inv()
                 * R.from_euler("xyz", ours[..., 3:6].reshape(-1, 3))).magnitude()
        assert angle.max() < 1e-5
        assert np.array_equal(ref[..., 6], ours[..., 6])


class _Ep:
    def __init__(self, T=40, seed=0):
        rng = np.random.default_rng(seed)
        self.length = T
        self.act_joint_velocity = np.clip(np.cumsum(rng.normal(0, 0.05, (T, 7)), 0), -1, 1)
        self.act_gripper_position = (np.arange(T) > 20).astype(float)
        self.gripper_position = (np.arange(T) > 22).astype(float)
        rots = R.from_rotvec(np.cumsum(rng.normal(0, 0.01, (T, 3)), 0))
        self.cartesian_position = np.c_[0.4 + np.cumsum(rng.normal(0, 0.003, (T, 3)), 0), rots.as_euler("xyz")]


def test_metrics_perfect_and_baselines():
    ep = _Ep()
    t = 15
    m = metrics.pi05_window_metrics(ep, t, (ep.act_joint_velocity[t : t + 8], ep.act_gripper_position[t : t + 8] > 0.5))
    assert m["cos"] == pytest.approx(1.0) and m["mae"] == 0.0 and m["grip_acc"] == 1.0
    z = metrics.pi05_window_metrics(ep, t, metrics.pi05_predictions(ep, t, None)["zero"])
    assert z["cos"] == 0.0
    c = ep.cartesian_position
    perfect = (c[t + 1 : t + 9, :3], R.from_euler("xyz", c[t + 1 : t + 9, 3:6]).as_matrix(),
               ep.act_gripper_position[t : t + 8] > 0.5)
    lm = metrics.lap_window_metrics(ep, t, perfect)
    assert lm["endpoint_mm"] < 1e-9 and lm["rot_deg"] < 1e-4 and lm["grip_acc"] == 1.0
    assert metrics.windows(40) == [0, 15, 30]  # 30 + 8 <= 39
    assert metrics.windows(38) == [0, 15]


def test_bootstrap_ci():
    model = {i: 1.0 + 0.01 * i for i in range(30)}
    base = {i: 0.5 for i in range(30)}
    b = metrics.bootstrap_diff(model, base)
    assert b["ci95"][0] > 0 and b["ci95"][0] <= b["mean_diff"] <= b["ci95"][1]
