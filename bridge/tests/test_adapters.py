"""Adapter tests (no model): alignment round trips, gripper mapping, the delta_eef path against the upstream
conversion, the virtual Franka (DROID control law, joint limits, re-synchronisation), the batched twin against
KinematicTwin, the batched replay against the single-arm classes, and the alignment profiles."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from bridge.adapters import replay
from bridge.adapters.alignment import Alignment
from bridge.adapters.delta_eef import DeltaEefAdapter, response_to_droid_targets
from bridge.adapters.franka import PANDA_Q_LOWER, PANDA_Q_UPPER, droid_cartesian_to_T, droid_joint_velocity_to_delta, panda_flange_chain
from bridge.adapters.virtual_franka import VirtualFranka
from bridge.core.transforms import make_T, matrix_to_pose7, pose7_to_matrix
from bridge.core.twin import ENLIGHT_REFERENCE_Q, KinematicTwin, KinematicTwinBatch, enlight_chain

Q_FRANKA_HOME = np.array([0.0, -0.4, 0.0, -2.2, 0.0, 1.9, 0.8])


@pytest.fixture(scope="module")
def al():
    return Alignment.load().with_base_offset([0.12, -0.03, 0.05])


def _random_T(rng, n):
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, :3, :3] = R.random(n, random_state=int(rng.integers(1 << 30))).as_matrix()
    T[:, :3, 3] = rng.uniform(-0.6, 0.6, (n, 3))
    return T


def test_alignment_round_trips(al):
    rng = np.random.default_rng(0)
    T = _random_T(rng, 20)
    assert np.allclose(al.canonical_to_link8(al.link8_to_canonical(T)), T, atol=1e-12)
    cart = np.c_[rng.uniform(0.2, 0.7, (20, 3)), R.random(20, random_state=3).as_euler("xyz")]
    back = al.pose7_to_droid_cart(al.droid_cart_to_pose7(cart))
    assert np.allclose(droid_cartesian_to_T(back), droid_cartesian_to_T(cart), atol=1e-10)


def test_alignment_chain_matches_config(al):
    """T_E_tcp = inv(T_F_E) T_F_link8 T_link8_gc T_gc_tcp, with the config values."""
    T_l8 = make_T(R.from_euler("xyz", [0.3, -0.2, 0.1]).as_matrix(), [0.5, 0.1, 0.3])
    tcp = al.link8_to_canonical(T_l8)
    # mount angle 0 deg about the flange axis
    T_l8_gc = make_T(np.eye(3), [0, 0, 0.1558])
    T_F_E = make_T(np.eye(3), [0.12, -0.03, 0.05])
    assert np.allclose(tcp, np.linalg.inv(T_F_E) @ T_l8 @ T_l8_gc, atol=1e-9)
    # the grasp centre sits 0.1558 m along the flange z axis
    assert np.allclose(tcp[:3, 3] + T_F_E[:3, 3], T_l8[:3, 3] + 0.1558 * T_l8[:3, 2], atol=1e-9)


def test_gripper_mapping(al):
    assert np.isclose(al.gripper_to_width(0.0), 0.085) and np.isclose(al.gripper_to_width(1.0), 0.0)
    g = np.linspace(0, 1, 11)
    assert np.allclose(al.width_to_gripper(al.gripper_to_width(g)), g)
    assert np.isclose(al.width_to_gripper(0.100), 0.0)  # wider than the 2F-85 stroke -> fully open
    assert np.all(al.gripper_to_width(np.array([-0.5, 1.5])) == np.array([0.085, 0.0]))


def test_delta_eef_adapter_matches_upstream_conversion(al):
    """chunk_to_canonical == upstream response_to_droid_targets on the measured pose mapped into DROID's frame,
    then mapped back to canonical."""
    rng = np.random.default_rng(1)
    ad = DeltaEefAdapter(al)
    for _ in range(5):
        meas = matrix_to_pose7(make_T(R.random(random_state=int(rng.integers(1000))).as_matrix(), rng.uniform(0.2, 0.5, 3)))
        width = rng.uniform(0, 0.085)
        resp = {"actions": np.c_[rng.normal(0, 0.03, (16, 3)), rng.normal(0, 0.1, (16, 3)), rng.uniform(0, 1, (16, 1))]}
        pose7, w = ad.chunk_to_canonical(resp, meas, width)
        cart, g = ad.droid_observation(meas, width)
        tg = response_to_droid_targets(resp, cart[:3], cart[3:6], 1.0 - float(g > 0.5), 8)
        ref = al.link8_to_canonical(droid_cartesian_to_T(tg[:, :6]))
        assert np.allclose(pose7_to_matrix(pose7), ref, atol=1e-9)
        assert np.allclose(w, al.gripper_to_width(tg[:, 6]))
    # a zero response holds the measured pose
    zero = {"actions": np.zeros((16, 7))}
    pose7, _ = ad.chunk_to_canonical(zero, meas, 0.05)
    assert np.allclose(pose7_to_matrix(pose7[0]), pose7_to_matrix(meas), atol=1e-9)


def test_virtual_franka_target_mode_is_droid_law(al):
    vf = VirtualFranka(al, Q_FRANKA_HOME, state_update="target")
    v = np.array([0.5, -0.3, 0.2, 0.1, -0.4, 0.3, 0.9])
    vf.apply(v, 0.0)
    assert np.allclose(vf.q_v, Q_FRANKA_HOME + 0.2 * v)
    v_big = np.array([2.0, -1.0, 0, 0, 0, 0, 0])  # max|v| > 1: scaled down by max
    q0 = vf.q_v.copy()
    vf.apply(v_big, 0.0)
    assert np.allclose(vf.q_v - q0, 0.2 * v_big / 2.0)
    assert np.allclose(droid_joint_velocity_to_delta(v_big), [0.2, -0.1, 0, 0, 0, 0, 0])


def test_virtual_franka_response_mode_and_limits(al):
    gain = np.full(7, 0.25)
    vf = VirtualFranka(al, Q_FRANKA_HOME, state_update="franka_response", gain=gain)
    v = np.full(7, 0.4)
    pose7, width = vf.apply(v, 1.0)
    assert np.allclose(vf.q_v, np.clip(Q_FRANKA_HOME + 0.25 * 0.2 * v, PANDA_Q_LOWER, PANDA_Q_UPPER))
    assert np.isclose(width, 0.0)
    assert np.allclose(pose7_to_matrix(pose7), al.link8_to_canonical(panda_flange_chain().fk(vf.q_v)), atol=1e-9)
    # joint limits: drive joint 4 (index 3, upper limit -0.0698) far past its limit
    vf = VirtualFranka(al, np.array([0, 0, 0, -0.1, 0, 1.5, 0]), state_update="target")
    for _ in range(5):
        vf.apply(np.array([0, 0, 0, 1.0, 0, 0, 0]), 0.0)
    assert np.isclose(vf.q_v[3], PANDA_Q_UPPER[3]) and np.all(vf.q_v <= PANDA_Q_UPPER + 1e-12)


def test_virtual_franka_resync(al):
    vf = VirtualFranka(al, Q_FRANKA_HOME, state_update="target")
    meas = vf.tcp_target()
    assert not vf.maybe_resync(meas) and vf.n_resync == 0  # in sync
    T = pose7_to_matrix(meas)
    T[:3, 3] += [0.02, 0.0, 0.0]
    assert not vf.maybe_resync(matrix_to_pose7(T))  # 2 cm < 3 cm threshold
    T[:3, 3] += [0.03, -0.02, 0.01]
    q_before = vf.q_v.copy()
    assert vf.maybe_resync(matrix_to_pose7(T)) and vf.n_resync == 1
    dp, dr = vf.drift(matrix_to_pose7(T))
    assert dp < 1e-3 and dr < 1e-2 and vf.last_resync["ok"]
    assert np.abs(vf.q_v - q_before).max() < 0.3  # IK seeded with q_v: stays on the same branch
    assert np.all(vf.q_v >= PANDA_Q_LOWER) and np.all(vf.q_v <= PANDA_Q_UPPER)


@pytest.mark.parametrize("tau", [0.0, 0.1])
def test_kinematic_twin_batch_matches_kinematic_twin(tau):
    rng = np.random.default_rng(2)
    chain = enlight_chain(True)
    T0 = chain.fk(ENLIGHT_REFERENCE_Q)
    ref = [KinematicTwin(("arm",), tau_arm=tau) for _ in range(3)]
    batch = KinematicTwinBatch(3, tau_arm=tau)
    for k in range(10):
        T = np.tile(T0, (3, 1, 1))
        T[:, :3, 3] += rng.normal(0, 0.03, (3, 3)) + 0.01 * k
        T[:, :3, :3] = T0[:3, :3] @ R.from_rotvec(rng.normal(0, 0.05, (3, 3))).as_matrix()
        mask = np.array([True, k % 2 == 0, True])
        batch.send_targets(T, mask=mask)
        batch.step(1 / 15, mask=mask)
        for i, tw in enumerate(ref):
            if mask[i]:
                tw.send_target("arm", matrix_to_pose7(T[i]), 0.05)
                tw.step(1 / 15)
        for i, tw in enumerate(ref):
            assert np.allclose(tw.get_state("arm").q, batch.q[i], atol=1e-10)


# Equivalence is asserted where the Enlight can reach the targets: when IK fails, its damped iterations amplify
# 1e-16 differences (e.g. a quaternion round trip) and the two implementations drift apart.
OFFSET = [0.15, 0.0, 0.15]


def _synthetic_episode(n=30, seed=3):
    """A short DROID-like episode generated with the Franka FK (observed q, joint-velocity actions)."""
    rng = np.random.default_rng(seed)
    v = np.clip(rng.normal(0, 0.15, (n, 7)), -1, 1)
    q = np.zeros((n, 7))
    q[0] = Q_FRANKA_HOME
    for t in range(1, n):
        q[t] = q[t - 1] + 0.25 * droid_joint_velocity_to_delta(v[t - 1])
    T = panda_flange_chain().fk(q)
    cart = np.c_[T[:, :3, 3], R.from_matrix(T[:, :3, :3]).as_euler("xyz")]

    @dataclasses.dataclass
    class Ep:
        index: int
        length: int
        cartesian_position: np.ndarray
        joint_position: np.ndarray
        act_joint_velocity: np.ndarray
        act_gripper_position: np.ndarray

    return Ep(0, n, cart, q, v, rng.uniform(0, 1, n))


def test_replay_virtual_franka_matches_single_arm_classes():
    al = Alignment.load().with_base_offset(OFFSET)
    al = dataclasses.replace(al, virtual_franka=al.virtual_franka | {"resync_pos_m": 0.001})  # exercise re-syncs
    ep = _synthetic_episode()
    rec = replay.load_recorded([ep])
    sim = replay.simulate(rec, al, np.array([OFFSET]), "virtual_franka", tau=0.1, settle_s=0.0)
    assert sim["ik_ok"][0, : ep.length - 1].all()
    twin = KinematicTwin(("arm",), tau_arm=0.1)
    T0 = al.link8_to_canonical(droid_cartesian_to_T(ep.cartesian_position[0]))
    q0, *_ = replay.enlight_initial_ik(enlight_chain(True), T0[None])
    twin._arms["arm"].q, twin._arms["arm"].q_target = q0[0].copy(), q0[0].copy()
    vf = VirtualFranka(al, ep.joint_position[0])
    pos = [twin.get_state("arm").tcp_pose[:3]]
    for t in range(ep.length - 1):
        if t > 0 and t % 8 == 0:  # the client checks drift before each request (every 8 steps)
            vf.maybe_resync(twin.get_state("arm").tcp_pose)
        pose7, _ = vf.apply(ep.act_joint_velocity[t - 1] if t >= 1 else np.zeros(7), 0.0)
        twin.send_target("arm", pose7, 0.05)
        twin.step(1 / 15)
        pos.append(twin.get_state("arm").tcp_pose[:3])
    assert np.allclose(np.array(pos), sim["twin_pos"][0, : ep.length], atol=1e-9)
    assert sim["n_resync"][0] == vf.n_resync and vf.n_resync >= 1


def test_replay_delta_eef_matches_adapter():
    """The batched delta_eef path equals DeltaEefAdapter.chunk_to_canonical fed with the oracle chunk."""
    from bridge.policies import labels

    al = Alignment.load().with_base_offset(OFFSET)
    ep = _synthetic_episode(seed=4)
    rec = replay.load_recorded([ep])
    sim = replay.simulate(rec, al, np.array([OFFSET]), "delta_eef", tau=0.05, settle_s=0.0)
    assert sim["ik_ok"][0, : ep.length - 1].all()
    ad = DeltaEefAdapter(al)
    chunks = labels.lap_label_chunks(ep.cartesian_position, ep.act_gripper_position)
    twin = KinematicTwin(("arm",), tau_arm=0.05)
    T0 = al.link8_to_canonical(droid_cartesian_to_T(ep.cartesian_position[0]))
    q0, *_ = replay.enlight_initial_ik(enlight_chain(True), T0[None])
    twin._arms["arm"].q, twin._arms["arm"].q_target = q0[0].copy(), q0[0].copy()
    pos = [twin.get_state("arm").tcp_pose[:3]]
    for t in range(ep.length - 1):
        if t % 8 == 0:
            st = twin.get_state("arm")
            tg, _ = ad.chunk_to_canonical({"actions": chunks[t]}, st.tcp_pose, 0.05)
        twin.send_target("arm", tg[t % 8], 0.05)
        twin.step(1 / 15)
        pos.append(twin.get_state("arm").tcp_pose[:3])
    assert np.allclose(np.array(pos), sim["twin_pos"][0, : ep.length], atol=1e-9)


def test_alignment_profiles():
    """Named profiles; the mount angle is 0 deg in every profile."""
    import yaml

    from bridge.adapters.alignment import DEFAULT_CONFIG

    names = sorted(yaml.safe_load(DEFAULT_CONFIG.read_text())["profiles"])
    assert names == ["pedestal", "table_pad"]
    assert Alignment.load().profile == "pedestal"
    for name in names:
        a = Alignment.load(profile=name)
        assert np.allclose(a.T_link8_gc[:3, :3], np.eye(3), atol=1e-12), name  # 0 deg about the flange axis
    ped, pad = Alignment.load(profile="pedestal"), Alignment.load(profile="table_pad")
    assert np.allclose(ped.T_F_E[:3, 3], [0.15, 0.0, 0.15]) and np.isclose(ped.T_link8_gc[2, 3], 0.1558)
    assert np.allclose(pad.T_F_E[:3, 3], [0.175, 0.0, 0.015]) and np.isclose(pad.T_link8_gc[2, 3], 0.1564)
    with pytest.raises(KeyError):
        Alignment.load(profile="nope")
