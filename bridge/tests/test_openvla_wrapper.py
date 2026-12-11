"""openvla wrapper: client parity and the response conversion.

Parity: the reference client openvla@c8f03f4, run from its own source. bridgev2_utils.resize_image,
openvla_utils.get_vla_action and deploy.get_openvla_prompt are taken out of their modules with ast (the modules import
the WidowX robot stack or start a server); get_vla_action runs with a recording stand-in for the processor and the
model. These tests need TensorFlow: run them in the openvla environment ($DATA_ROOT/envs/openvla,
setup/setup_openvla_env.sh); elsewhere they are skipped.
Conversion: against bridge_data_robot@b841131 widowx_envs/utils/transformation_utils.py (state2transform,
transform2state, action2transform_local), imported from its file, and on the extracted BridgeData V2 sample
($DATA_ROOT/eval/openvla_bridge/episodes, bridge/scripts/bridge_v2_extract.py) when present.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import pathlib
import types

import numpy as np
import pytest

from bridge.policies import openvla_7b as V

DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])
OPENVLA = DATA_ROOT / "third_party/openvla"
BDR = DATA_ROOT / "third_party/bridge_data_robot/widowx_envs/widowx_envs/utils/transformation_utils.py"
EPISODES = DATA_ROOT / "eval/openvla_bridge/episodes"
CKPT_NAME = str(DATA_ROOT / "checkpoints/openvla_7b/47a0ec7fc4ec123775a391911046cf33cf9ed83f")


def _functions(path: pathlib.Path, names: set[str], ns: dict) -> dict:
    """Execute only the named top-level functions and assignments of an upstream file in namespace ns."""
    tree = ast.parse(path.read_text())
    keep = [n for n in tree.body
            if (isinstance(n, ast.FunctionDef) and n.name in names)
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in names for t in n.targets))]
    found = {getattr(n, "name", None) or n.targets[0].id for n in keep}
    assert found == names, (names - found)
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), ns)
    return ns


@pytest.fixture(scope="module")
def tf():
    return pytest.importorskip("tensorflow")


@pytest.fixture(scope="module")
def upstream(tf):
    if not (OPENVLA / "experiments/robot/bridge/bridgev2_utils.py").exists():
        pytest.skip("openvla checkout not available")
    from PIL import Image

    ns = _functions(OPENVLA / "experiments/robot/bridge/bridgev2_utils.py", {"resize_image", "get_preprocessed_image"},
                    {"tf": tf, "np": np})
    ns2 = _functions(OPENVLA / "experiments/robot/openvla_utils.py", {"get_vla_action", "OPENVLA_V01_SYSTEM_PROMPT"},
                     {"tf": tf, "np": np, "Image": Image, "DEVICE": "cpu", "crop_and_resize": None,
                      "torch": types.SimpleNamespace(bfloat16="bfloat16")})
    ns3 = _functions(OPENVLA / "vla-scripts/deploy.py", {"get_openvla_prompt", "SYSTEM_PROMPT"}, {})
    return {"resize_image": ns["resize_image"], "get_preprocessed_image": ns["get_preprocessed_image"],
            "get_vla_action": ns2["get_vla_action"], "deploy_prompt": ns3["get_openvla_prompt"]}


def _bridge_frames(n=3):
    files = sorted(EPISODES.glob("ep_*.npz"))[:n]
    return [np.load(f)["image_0"][i] for f in files for i in (0, 5)]


@pytest.mark.parametrize("hw", [(256, 256), (480, 640), (180, 320)])
def test_resize_matches_reference(upstream, hw):
    rng = np.random.default_rng(hw[0])
    imgs = [rng.integers(0, 256, (*hw, 3), dtype=np.uint8)]
    if hw == (256, 256) and EPISODES.exists():
        imgs += _bridge_frames()
    for img in imgs:
        obs = {"full_image": img.copy()}
        ref = upstream["get_preprocessed_image"](obs, 224)  # run_bridgev2_eval.py:141 with resize_size 224
        ours = V.build_request(img, "Put the Spoon in the pot")["image"]
        assert ref.dtype == ours.dtype == np.uint8 and ours.shape == (224, 224, 3)
        assert np.array_equal(ref, ours)


class _Recorder:
    """Stand-in for the processor and the model in get_vla_action: records what the reference passes."""

    def __init__(self):
        self.calls = []

    def __call__(self, prompt, image):  # processor(prompt, image)
        self.calls.append({"prompt": prompt, "image": np.asarray(image), "mode": image.mode})
        return self

    def to(self, *a, **k):
        return self

    def keys(self):
        return []

    def predict_action(self, unnorm_key=None, do_sample=None, **kw):
        self.calls[-1].update(unnorm_key=unnorm_key, do_sample=do_sample)
        return np.zeros(7)


@pytest.mark.parametrize("label", ["Put the Spoon in the pot", "close oven", "PICK UP THE CARROT"])
def test_request_matches_get_vla_action(upstream, label):
    rng = np.random.default_rng(1)
    full = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    obs = {"full_image": full.copy()}
    obs["full_image"] = upstream["get_preprocessed_image"](obs, 224)
    rec = _Recorder()
    upstream["get_vla_action"](rec, rec, CKPT_NAME, obs, label, "bridge_orig", center_crop=False)
    call = rec.calls[0]
    req = V.build_request(full, label)
    assert call["prompt"] == V.build_prompt(label) == upstream["deploy_prompt"](req["instruction"], CKPT_NAME)
    assert call["mode"] == "RGB" and np.array_equal(call["image"], req["image"])
    assert call["unnorm_key"] == req["unnorm_key"] == V.UNNORM_KEY and call["do_sample"] is False


# ----------------------------------------------------------------------------- conversion
@pytest.fixture(scope="module")
def bdr():
    if not BDR.exists():
        pytest.skip("bridge_data_robot checkout not available")
    module_spec = importlib.util.spec_from_file_location("bdr_transformation_utils", BDR)
    mod = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(mod)
    return mod


def _states(rng, n=200):
    return np.c_[rng.uniform(0.15, 0.4, (n, 3)), rng.uniform(-1.2, 1.2, (n, 3)), rng.uniform(0, 1, (n, 1))]


def test_frames_match_bridge_data_robot(bdr):
    rng = np.random.default_rng(0)
    for s in _states(rng):
        T_ref, g = bdr.state2transform(s, V.DEFAULT_ROTATION)
        assert np.allclose(V.ee_pose(s), T_ref, atol=1e-12)
        assert np.allclose(V.euler_to_matrix(s[3:6]), bdr.eulerAnglesToRotationMatrix(s[3:6]), atol=1e-12)
        back = bdr.transform2state(T_ref, float(s[6]), V.DEFAULT_ROTATION)
        assert np.allclose(back[3:6], V.matrix_to_euler(T_ref[:3, :3] @ V.DEFAULT_ROTATION.T), atol=1e-12)
        assert np.allclose(back[:6], s[:6], atol=1e-9)  # pitch within (-pi/2, pi/2): unique Euler angles


def test_executor_pose_matches_bridge_data_robot(bdr):
    rng = np.random.default_rng(1)
    for s in _states(rng, 50):
        a = np.r_[rng.normal(0, 0.01, 3), rng.normal(0, 0.05, 3), 1.0]
        prev = V.ee_pose(s)
        delta, _ = bdr.action2transform_local(a, s[:3])
        assert np.allclose(V.executor_pose(prev, a, s[:3]), delta @ prev, atol=1e-12)


def test_target_state_reproduces_next_state_on_bridge():
    files = sorted(EPISODES.glob("ep_*.npz"))
    if not files:
        pytest.skip("BridgeData V2 sample not extracted")
    worst_p, worst_r = 0.0, 0.0
    for f in files[:20]:
        d = np.load(f)
        s, lab, t = d["state"].astype(np.float64), d["label"].astype(np.float64), d["label_t"]
        tgt = V.target_state(s[t], lab)
        worst_p = max(worst_p, np.abs(tgt[:, :3] - s[t + 1, :3]).max())
        R_a, R_b = V.ee_pose(tgt)[:, :3, :3], V.ee_pose(s[t + 1])[:, :3, :3]
        cos = np.clip((np.einsum("nij,nij->n", R_a, R_b) - 1) / 2, -1, 1)
        worst_r = max(worst_r, np.arccos(cos).max())
    assert worst_p < 1e-6 and worst_r < 1e-5  # float32 labels and states


def test_tcp_after_action_reproduces_next_tcp_on_bridge():
    """From the observed TCP pose (not the state), the oracle label gives the reached TCP pose at t+1 (the path of
    bridge/scripts/tip_space.py)."""
    files = sorted(EPISODES.glob("ep_*.npz"))
    if not files:
        pytest.skip("BridgeData V2 sample not extracted")
    cfg = V.load_config()
    T_ee_tcp = V.T_EE_TCP(cfg)
    worst_p, worst_r, worst_s = 0.0, 0.0, 0.0
    for f in files[:20]:
        d = np.load(f)
        s, lab, t = d["state"].astype(np.float64), d["label"].astype(np.float64), d["label_t"]
        tcp = V.ee_pose(s) @ T_ee_tcp
        for i, ti in enumerate(t):
            worst_s = max(worst_s, np.abs(V.state_from_tcp(tcp[ti], cfg) - s[ti, :6]).max())
            T1 = V.tcp_after_action(tcp[ti], lab[i], cfg)
            worst_p = max(worst_p, np.abs(T1[:3, 3] - tcp[ti + 1][:3, 3]).max())
            c = np.clip((np.trace(T1[:3, :3].T @ tcp[ti + 1][:3, :3]) - 1) / 2, -1, 1)
            worst_r = max(worst_r, float(np.arccos(c)))
    assert worst_s < 1e-9  # the state round trip (no Euler wrap in the sample)
    assert worst_p < 1e-6 and worst_r < 1e-5  # float32 labels and states
    assert np.allclose(V.tcp_after_action(tcp[0], np.zeros(7), cfg), tcp[0])


def test_canonical_target_axes():
    cfg = V.load_config()
    s0 = np.array([0.30, 0.0, 0.05, 0.0, 0.0, 0.0, 1.0])
    T, w = V.canonical_target(s0, np.zeros(7), cfg)
    assert np.allclose(T[:3, 2], [0, 0, -1])  # zero Euler angles = tool pointing down; tcp z = approach
    assert np.allclose(T[:3, 1], [0, 1, 0])  # finger travel along the WidowX ee y axis
    assert np.allclose(T[:3, 3], np.array(cfg["base_alignment"]["xyz_m"]) + s0[:3])
    assert w == 0.0  # the gripper value of the action (0 = close), not of the state
    _, w_open = V.canonical_target(s0, np.r_[np.zeros(6), 0.996], cfg)
    assert w_open == cfg["gripper"]["open_width_m"]
