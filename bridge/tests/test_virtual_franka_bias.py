"""The bias-corrected virtual Franka state update ``franka_response_bias``.

The adapter's ResponseBias is an independent implementation of the fit script's Model.predict
(bridge/scripts/fit_response_bias.py); these tests check that both agree, that the update reduces to
franka_response without offsets, that the absolute-target form matches the velocity form, and that the
committed parameter file carries its provenance.
"""

from __future__ import annotations

import json
import pathlib
import re

import numpy as np
import pytest
import yaml

from bridge.adapters import replay
from bridge.adapters.alignment import Alignment
from bridge.adapters.franka import PANDA_Q_LOWER, PANDA_Q_UPPER, droid_joint_velocity_to_delta
from bridge.adapters.virtual_franka import DEFAULT_BIAS_FILE, ResponseBias, VirtualFranka
from bridge.scripts import fit_response_bias as fit
from bridge.tests.test_adapters import OFFSET, Q_FRANKA_HOME, _synthetic_episode

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _synthetic_transitions(n=3000, seed=0) -> dict:
    """q inside the Panda limits, d like DROID's deltas, y = dead-banded gain response + offsets + noise."""
    rng = np.random.default_rng(seed)
    lo, hi = PANDA_Q_LOWER + 0.2, PANDA_Q_UPPER - 0.2
    Q = rng.uniform(lo, hi, (n, 7))
    D = rng.normal(0, 0.03, (n, 7))
    w = np.linspace(0.005, 0.02, 7)
    Y = 0.3 * np.sign(D) * np.maximum(np.abs(D) - w, 0) + 1e-3 * (1 + 0.5 * np.sin(Q)) + rng.normal(0, 2e-3, (n, 7))
    return {"Y": Y, "D": D, "Q": Q, "G": np.zeros(n, bool), "E": rng.integers(0, 40, n)}


def _write_config(tmp_path: pathlib.Path, model: fit.Model, name: str = "bias.json") -> pathlib.Path:
    p = tmp_path / name
    p.write_text(json.dumps({"model": model.name, "meets_all_criteria": False, "parameters": model.to_dict()}))
    return p


@pytest.fixture(scope="module")
def tr():
    return _synthetic_transitions()


@pytest.mark.parametrize("name", ["gain_offset", "gain_gravity_offset", "gain_trig_offset", "deadband_offset"])
def test_response_bias_matches_fit_script(tmp_path, tr, name):
    gf = fit.gravity_features(tr["Q"])
    m = fit.Model(name).fit(tr, gf, inner_groups=tr["E"])
    rb = ResponseBias(_write_config(tmp_path, m))
    rng = np.random.default_rng(1)
    q = rng.uniform(PANDA_Q_LOWER + 0.2, PANDA_Q_UPPER - 0.2, (200, 7))
    d = rng.normal(0, 0.03, (200, 7))
    assert np.allclose(rb.step(q, d), m.predict(q, d), rtol=0, atol=1e-12)
    assert np.allclose(rb.offset(q), m.offset(q), rtol=0, atol=1e-12)
    # the command d0(q) at which the model predicts no motion (offset in joint-target units)
    assert np.allclose(rb.step(q, rb.rest_offset(q)), 0.0, atol=1e-12)
    if name == "gain_gravity_offset":  # gravity has no torque about the vertical J1 axis; the flange point lies on the J7 axis
        assert m.dropped[0] == [2, 3, 4, 5] and m.dropped[6] == [2, 5]
    if name == "deadband_offset":
        assert np.all(np.array(m.w) > 0) and m.n_params() == 21


def test_bias_without_offsets_is_franka_response(tmp_path):
    al = Alignment.load()
    gain = al.virtual_franka["response_gain"]
    m = fit.Model("gain_offset")
    m.coef, m.dropped, m.ridge, m.w = [np.array([g, 0.0]) for g in gain], [[]] * 7, [0.0] * 7, [0.0] * 7
    path = _write_config(tmp_path, m)
    a = VirtualFranka(al, Q_FRANKA_HOME, state_update="franka_response")
    b = VirtualFranka(al, Q_FRANKA_HOME, state_update="franka_response_bias", bias=path)
    rng = np.random.default_rng(2)
    for _ in range(20):
        v = rng.uniform(-1.5, 1.5, 7)
        a.apply(v, 0.0)
        b.apply(v, 0.0)
    assert np.allclose(a.q_v, b.q_v, rtol=0, atol=1e-14)


@pytest.mark.parametrize("update", ["target", "franka_response", "franka_response_bias"])
def test_absolute_target_form_matches_velocity_form(tmp_path, tr, update):
    al = Alignment.load()
    path = _write_config(tmp_path, fit.Model("deadband_offset").fit(tr))
    a = VirtualFranka(al, Q_FRANKA_HOME, state_update=update, bias=path)
    b = VirtualFranka(al, Q_FRANKA_HOME, state_update=update, bias=path)
    rng = np.random.default_rng(3)
    for _ in range(20):
        v = rng.uniform(-1.2, 1.2, 7)
        pa, _ = a.apply(v, 0.0)
        pb, _ = b.apply_target(b.q_v + droid_joint_velocity_to_delta(v), 0.0)  # DROID: target = position + delta
        assert np.allclose(a.q_v, b.q_v, rtol=0, atol=1e-12) and np.allclose(pa, pb, atol=1e-12)
    # absolute-target form, franka_response: q_v <- q_v + gain * (q_target - q_v)
    if update == "franka_response":
        q_t = Q_FRANKA_HOME + 0.1
        c = VirtualFranka(al, Q_FRANKA_HOME, state_update=update)
        c.apply_target(q_t, 0.0)
        assert np.allclose(c.q_v, Q_FRANKA_HOME + al.virtual_franka["response_gain"] * 0.1)


def test_replay_simulate_bias_matches_single_arm_class(tmp_path, tr):
    """The batched replay of bridge/adapters/replay.py (used by closed_loop_replay.py) applies the same update as
    VirtualFranka."""
    path = _write_config(tmp_path, fit.Model("gain_gravity_offset").fit(tr, fit.gravity_features(tr["Q"])))
    al = Alignment.load().with_base_offset(OFFSET)
    ep = _synthetic_episode()
    rec = replay.load_recorded([ep])
    sim = replay.simulate(rec, al, np.array([OFFSET]), "virtual_franka", tau=0.0, settle_s=0.0,
                          state_update="franka_response_bias", bias=path, resync_every=10**6)
    vf = VirtualFranka(al, ep.joint_position[0], state_update="franka_response_bias", bias=path)
    targets = []
    for t in range(ep.length - 1):
        pose7, _ = vf.apply(ep.act_joint_velocity[t - 1] if t >= 1 else np.zeros(7), 0.0)
        targets.append(pose7[:3])
    assert np.allclose(np.array(targets), sim["target_pos"][0, : ep.length - 1], atol=1e-9)
    with pytest.raises(ValueError):
        replay.simulate(rec, al, np.array([OFFSET]), "virtual_franka", state_update="nonsense")


def test_committed_bias_config_and_default_state_update():
    cfg = json.loads(DEFAULT_BIAS_FILE.read_text())
    assert cfg["fit_script"] == "bridge/scripts/fit_response_bias.py"
    assert re.fullmatch(r"[0-9a-f]{64}", cfg["data_hash_sha256"])
    assert set(cfg["cross_validation"]) == {"5fold", "leave_one_lab_out"}
    assert isinstance(cfg["meets_all_criteria"], bool) and cfg["selection_rule"]
    rb = ResponseBias()
    assert rb.model == cfg["model"] and rb.coef.shape[0] == 7
    # the default state update (alignment.yaml) is franka_response, not the bias-corrected one
    raw = yaml.safe_load((ROOT / "bridge/configs/alignment.yaml").read_text())
    assert raw["virtual_franka"]["state_update"]["value"] == "franka_response"
    assert VirtualFranka(Alignment.load(), Q_FRANKA_HOME).state_update == "franka_response"
