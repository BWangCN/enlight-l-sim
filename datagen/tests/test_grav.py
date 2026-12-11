"""Unit tests of the Grav gripper model (datagen/agents/grav.py) and of its controller
(datagen/agents/controllers.py GravWidthController). CPU backend; the partial-reset test runs a GPU
subprocess and is skipped without CUDA.

Run: source env.sh && $DG_PY -m pytest -q datagen/tests/test_grav.py
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch
import trimesh

from datagen.agents import grav

ASSETS = pathlib.Path(os.environ["DG_ASSETS"])
TIP_MESH = ASSETS / "enlight_l_grav/meshes/Grav/collision/finger_tip.stl"


def tip_vertices_in_tip_frame() -> np.ndarray:
    """Finger-tip collision mesh in the tip frame: scale 1e-3, rpy (0, 0, pi/2) (URDF collision origin)."""
    m = trimesh.load(TIP_MESH)
    v = np.asarray(m.vertices) * 1e-3
    c, s = np.cos(np.pi / 2), np.sin(np.pi / 2)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return v @ Rz.T


def test_pad_face_from_mesh():
    v = tip_vertices_in_tip_frame()
    y_max = v[:, 1].max()
    assert abs(y_max - grav.PAD_FACE_Y) < 1e-5, y_max
    face = v[np.abs(v[:, 1] - y_max) < 1e-4]
    length = face[:, 2].max() - face[:, 2].min()
    width = face[:, 0].max() - face[:, 0].min()
    assert abs(length - 0.0357) < 5e-4, length
    assert abs(width - 0.0133) < 5e-4, width


def test_gap_relation_range_and_inverse():
    th = np.linspace(grav.THETA_LOWER, grav.THETA_UPPER, 101)
    assert np.allclose(grav.theta_from_gap(grav.gap_from_theta(th)), th, atol=1e-9)
    assert abs(grav.gap_from_theta(grav.THETA_LOWER) - 0.00017) < 2e-5
    assert abs(grav.gap_from_theta(grav.THETA_UPPER) - 0.10010) < 2e-5
    # torch and numpy agree
    t = torch.tensor(th, dtype=torch.float64)
    assert np.allclose(grav.gap_from_theta(t).numpy(), grav.gap_from_theta(th))
    # out-of-range gaps clip to the joint limits
    assert grav.theta_from_gap(-0.01) == pytest.approx(grav.THETA_LOWER)
    assert grav.theta_from_gap(0.2) == pytest.approx(grav.THETA_UPPER)


def test_relation_against_linkage_formula_and_upstream_mimic():
    """The linkage geometry gives gap = 0.116 (sin(theta) + 0.1544); the mesh gives offset 0.15586 (0.16 mm more).
    The upstream linear mimic theta = 9.404 w - 0.155 opens the pads 4.2 mm wider than commanded at 60 mm."""
    assert abs(grav.GAP_OFFSET / grav.GAP_GAIN - 0.15586) < 5e-5
    assert abs((grav.GAP_OFFSET - 0.116 * 0.1544) * 1000 - 0.16) < 0.01
    w = 0.060
    gap_upstream = grav.gap_from_theta(9.404 * w - 0.155)
    assert abs((gap_upstream - w) * 1000 - 4.24) < 0.05


@pytest.fixture(scope="module")
def cpu_env():
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401
    import datagen.tasks.grasp_test  # noqa: F401

    env = gym.make("EnlightGraspTest-v1", object_kind="none", control_mode="pd_joint_pos", sim_backend="physx_cpu",
                   obs_mode="state_dict")
    env.reset(seed=0)
    yield env
    env.close()


def test_reported_width_equals_geometry(cpu_env):
    from datagen.agents.enlight import gripper_qpos

    u = cpu_env.unwrapped
    q_arm = u.agent.arm_qpos[0].numpy()
    for w in [0.0002, 0.025, 0.05, 0.06, 0.075, 0.1]:
        u.agent.robot.set_qpos(torch.tensor(np.concatenate([q_arm, gripper_qpos(w)])[None], dtype=torch.float32))
        assert float(u.agent.gripper_width[0]) == pytest.approx(w, abs=2e-5)


def test_controller_ramp_speed_and_state(cpu_env):
    u = cpu_env.unwrapped
    ctrl = u.agent.controller.controllers["gripper"]
    cpu_env.reset(seed=1)
    q_arm = u.agent.arm_qpos[0].numpy()
    g0 = float(ctrl._gap_target[0])
    assert g0 == pytest.approx(0.1, abs=1e-3)
    cpu_env.step(np.concatenate([q_arm, [0.0]]).astype(np.float32))
    # one control step = 1/15 s; the target moves at the gripper speed the bridge commands (0.05 m/s)
    from datagen.config import grav_command_params

    speed, _ = grav_command_params()
    assert ctrl.config.max_speed == pytest.approx(speed)
    moved = g0 - float(ctrl._gap_target[0])
    assert moved == pytest.approx(speed / 15, abs=1e-6)
    st = {k: v.clone() for k, v in ctrl.get_state().items()}
    cpu_env.step(np.concatenate([q_arm, [0.0]]).astype(np.float32))
    ctrl.set_state(st)
    assert float(ctrl._gap_target[0]) == pytest.approx(float(st["gap_target"][0]))
    assert float(ctrl._gap_command[0]) == pytest.approx(0.0)


GPU_SCRIPT = r'''
import numpy as np, torch, gymnasium as gym
import mani_skill.envs, datagen.tasks.grasp_test
env = gym.make("EnlightGraspTest-v1", object_kind="none", control_mode="pd_joint_pos", sim_backend="physx_cuda",
               num_envs=4, obs_mode="state_dict")
env.reset(seed=list(range(4)))
u = env.unwrapped
ctrl = u.agent.controller.controllers["gripper"]
q = u.agent.arm_qpos.clone()
a = torch.cat([q, torch.zeros(4, 1, device=q.device)], 1)
for _ in range(36):  # 2.4 s: 0.1 m at 0.05 m/s, then settle
    env.step(a)
before = ctrl._gap_target.clone()
env.reset(options=dict(env_idx=torch.tensor([0])))
after = ctrl._gap_target.clone()
# GPU sub-step targets reach PhysX: after 36 steps (2.4 s) the closed gripper's measured gap is near 0
print("RESULT", float(before[0]), float(after[0]), float((after[1:] - before[1:]).abs().max()), float(u.agent.gripper_width[1:].max()))
'''


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gpu_partial_reset_keeps_other_envs_and_substep_targets():
    r = subprocess.run([sys.executable, "-c", GPU_SCRIPT], capture_output=True, text=True, timeout=600,
                       cwd=pathlib.Path(__file__).resolve().parents[2])
    line = [l for l in r.stdout.splitlines() if l.startswith("RESULT")]
    assert line, r.stdout[-2000:] + r.stderr[-4000:]
    b0, a0, d_other, w_other = map(float, line[0].split()[1:])
    assert b0 == pytest.approx(0.0, abs=1e-6)  # env 0 was closing
    assert a0 == pytest.approx(0.1, abs=2e-3)  # env 0 reset: open again
    assert d_other < 1e-7  # envs 1-3 untouched by env 0's reset
    assert w_other < 0.002  # GPU fingers closed: sub-step targets are applied


def test_parallelogram_closed_and_force_mode(cpu_env):
    """The closure points of both parallelograms coincide, the pads stay parallel, and free motion follows
    the commanded gap; the loop is closed by constraints (datagen/agents/enlight.py)."""
    import sapien
    from datagen.agents.enlight import EnlightLGrav

    u = cpu_env.unwrapped
    cpu_env.reset(seed=2)
    q_arm = u.agent.arm_qpos[0].numpy()
    for w in (0.08, 0.03):
        for _ in range(30):
            cpu_env.step(np.concatenate([q_arm, [w]]).astype(np.float32))
        assert float(u.agent.gripper_width[0]) == pytest.approx(w, abs=5e-4)
        r = u.agent.robot
        for side in ("left", "right"):
            a = (r.links_map[f"{side}_inner_bar"].pose * sapien.Pose(EnlightLGrav.LOOP_INNER_BAR_END)).p
            b = (r.links_map[f"{side}_finger_mount"].pose * sapien.Pose(EnlightLGrav.LOOP_MOUNT_POINT)).p
            assert float(torch.linalg.norm(a - b)) < 2e-4
        q = r.get_qpos()[0]
        names = [j.name for j in r.get_active_joints()]
        for side in ("left", "right"):
            th = float(q[names.index(f"{side}_outer_knuckle_joint")])
            phi = float(q[names.index(f"{side}_inner_finger_joint")])
            assert abs(th + phi) < 2e-3  # mount parallel to the gripper base


def test_grasp_test_raised_start():
    """EnlightGraspTest-v1 with an object starts from RAISED_Q: tool down, 0.30 m above the table."""
    import gymnasium as gym

    import datagen.tasks  # noqa: F401
    from datagen.tasks.grasp_test import RAISED_TCP_BASE

    env = gym.make("EnlightGraspTest-v1", object_kind="cylinder", control_mode="pd_joint_pos", sim_backend="physx_cpu",
                   obs_mode="state_dict", robot_init_qpos_noise=0.0)
    env.reset(seed=0)
    p = env.unwrapped.robot_state_bridge()["tcp_pose"][0].cpu().numpy()
    assert np.allclose(p[:3], RAISED_TCP_BASE, atol=1e-3)
    assert abs(abs(p[5]) - 1.0) < 1e-3  # quaternion (0, 0, 1, 0): tool z pointing down
    env.close()
