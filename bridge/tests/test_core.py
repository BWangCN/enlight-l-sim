"""Tests of the kinematics, the KinematicTwin and the SafetyEnvelope."""

from __future__ import annotations

import numpy as np
import pytest

from bridge.adapters.franka import droid_joint_velocity_to_delta, panda_flange_chain
from bridge.core.safety import SafetyConfig, SafetyEnvelope, SafetyViolation
from bridge.core.transforms import matrix_to_pose7, pose7_to_matrix
from bridge.core.twin import ENLIGHT_REFERENCE_Q, KinematicTwin, enlight_chain


def test_enlight_reference_poses_from_spec():
    flange = enlight_chain(with_gripper=False, use_soft_limits=False)
    assert np.allclose(flange.fk(ENLIGHT_REFERENCE_Q)[:3, 3], [0.4009, 0.0, 0.1202], atol=5e-4)
    assert np.allclose(flange.fk(np.zeros(7))[:3, 3], [0.0, 0.0, 1.012], atol=5e-4)


def test_grav_tcp_is_018_along_flange_z():
    flange = enlight_chain(with_gripper=False).fk(ENLIGHT_REFERENCE_Q)
    tcp = enlight_chain(with_gripper=True).fk(ENLIGHT_REFERENCE_Q)
    assert np.allclose(np.linalg.inv(flange) @ tcp, _tz(0.18), atol=1e-9)


def _tz(z):
    T = np.eye(4)
    T[2, 3] = z
    return T


@pytest.mark.parametrize("chain_fn", [lambda: enlight_chain(True), panda_flange_chain])
def test_ik_roundtrip(chain_fn):
    c = chain_fn()
    rng = np.random.default_rng(0)
    lo, hi = c.lower, c.upper
    q = rng.uniform(lo + 0.3 * (hi - lo), hi - 0.3 * (hi - lo), size=(100, c.dof))
    T = c.fk(q)
    qi, ok, pe, re = c.ik(T, q + rng.normal(0, 0.1, q.shape))
    assert ok.mean() > 0.97
    assert np.all((qi >= lo - 1e-9) & (qi <= hi + 1e-9))


def test_jacobian_matches_finite_differences():
    c = panda_flange_chain()
    q = np.array([0.1, -0.4, 0.2, -2.0, 0.1, 1.8, 0.5])
    J, T0 = c.jacobian(q)
    eps = 1e-6
    for i in range(7):
        dq = np.zeros(7)
        dq[i] = eps
        T1 = c.fk(q + dq)
        assert np.allclose((T1[:3, 3] - T0[0, :3, 3]) / eps, J[0, :3, i], atol=1e-5)


def test_panda_flange_at_ready_pose():
    # Panda "ready" pose q = [0, -pi/4, 0, -3pi/4, 0, pi/2, pi/4] puts panda_link8 at about (0.307, 0, 0.590)
    q = np.array([0, -np.pi / 4, 0, -3 * np.pi / 4, 0, np.pi / 2, np.pi / 4])
    p = panda_flange_chain().fk(q)[:3, 3]
    assert np.allclose(p, [0.3069, 0.0, 0.5903], atol=2e-3)


def test_droid_joint_velocity_to_delta():
    v = np.array([0.5, -0.2, 0.0, 0.1, 0.0, 0.0, 0.3])
    assert np.allclose(droid_joint_velocity_to_delta(v), 0.2 * v)
    v2 = np.array([2.0, -1.0, 0, 0, 0, 0, 0.5])
    assert np.allclose(droid_joint_velocity_to_delta(v2), 0.2 * v2 / 2.0)


def test_twin_tracks_targets_and_lag():
    tw = KinematicTwin(("left", "right"), tau_arm=0.1)
    s = tw.get_state("left")
    tgt = s.tcp_pose.copy()
    tgt[1] += 0.05
    tw.send_target("left", tgt, 0.04)
    assert tw.get_state("left").extras["ik_ok"]
    assert np.linalg.norm(tw.get_state("left").tcp_pose[:3] - s.tcp_pose[:3]) < 1e-9  # lag: not moved yet
    for _ in range(100):
        tw.step(0.01)
    assert np.linalg.norm(tw.get_state("left").tcp_pose[:3] - tgt[:3]) < 2e-4
    assert np.allclose(tw.get_state("right").tcp_pose, s.tcp_pose)  # other arm untouched
    tw.stop()
    assert tw.get_images() == {}


def test_safety_envelope_clamps_and_raises():
    cur = np.array([0.4, 0.0, 0.3, 0.0, 1.0, 0.0, 0.0])
    env = SafetyEnvelope(SafetyConfig(max_translation_per_cmd=0.02, max_rotation_per_cmd=0.1,
                                      max_linear_vel=1.0, max_angular_vel=10.0))
    tgt = cur.copy()
    tgt[:3] += [0.1, 0.0, 0.0]
    out, w, viol = env.apply(cur, tgt, 0.2, dt=1 / 15)
    assert np.isclose(np.linalg.norm(out[:3] - cur[:3]), 0.02)
    assert w == 0.1 and {v.kind for v in viol} == {"translation_step", "gripper_range"}
    # rotation clamp
    from scipy.spatial.transform import Rotation as R

    r = (R.from_rotvec([0, 0, 0.5]) * R.from_quat([1.0, 0, 0, 0])).as_quat()
    tgt = cur.copy()
    tgt[3:] = [r[3], r[0], r[1], r[2]]
    out, _, viol = env.apply(cur, tgt, 0.05)
    ang = (R.from_quat(np.r_[out[4:], out[3]]) * R.from_quat(np.r_[cur[4:], cur[3]]).inv()).magnitude()
    assert np.isclose(ang, 0.1, atol=1e-6) and viol[0].kind == "rotation_step"
    # workspace + velocity cap (velocity tighter than per-command limit)
    env2 = SafetyEnvelope(SafetyConfig(workspace_max=(0.5, 0.45, 0.7), max_linear_vel=0.15))
    tgt = cur.copy()
    tgt[0] = 0.9
    out, _, viol = env2.apply(cur, tgt, 0.05, dt=0.1)
    assert out[0] <= 0.5 and np.isclose(np.linalg.norm(out[:3] - cur[:3]), 0.015)
    env3 = SafetyEnvelope(SafetyConfig(on_violation="raise"))
    with pytest.raises(SafetyViolation):
        env3.apply(cur, tgt, 0.05)


def test_pose7_roundtrip():
    rng = np.random.default_rng(1)
    q = rng.normal(size=(10, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    p = np.concatenate([rng.normal(size=(10, 3)), q * np.sign(q[:, :1])], axis=1)
    assert np.allclose(matrix_to_pose7(pose7_to_matrix(p)), p)
