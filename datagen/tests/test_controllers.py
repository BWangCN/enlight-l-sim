"""The batched tool chain of datagen/agents/controllers.py (forward kinematics, geometric Jacobian) against
pytorch_kinematics (the implementation it replaced) and against the simulated articulation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from datagen.agents.controllers import ToolChain
from datagen.agents.enlight import URDF_PATH


def _pk_chain():
    import pytorch_kinematics as pk

    with open(URDF_PATH, "rb") as f:
        return pk.build_serial_chain_from_urdf(f.read(), end_link_name="grav_tcp")


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_fk_and_jacobian_match_pytorch_kinematics(device):
    chain = ToolChain(URDF_PATH, "grav_tcp", device)
    ref = _pk_chain().to(device=device)
    g = torch.Generator().manual_seed(0)
    q = (torch.rand((256, 7), generator=g) * 2 - 1) * 2.0
    q = q.to(device)
    T, J = chain.fk_jacobian(q)
    assert torch.allclose(T, ref.forward_kinematics(q).get_matrix(), atol=2e-5)
    assert torch.allclose(J, ref.jacobian(q), atol=2e-5)
    assert torch.allclose(chain.fk(q), T)


def test_fk_matches_simulated_tool_link():
    import gymnasium as gym

    import mani_skill.envs  # noqa: F401

    import datagen.tasks  # noqa: F401

    env = gym.make("EnlightPickCube-v1", obs_mode="none", control_mode="pd_joint_pos", sim_backend="physx_cpu")
    env.reset(seed=0)
    u = env.unwrapped
    chain = ToolChain(URDF_PATH, "grav_tcp", "cpu")
    rng = np.random.default_rng(0)
    for _ in range(5):
        qpos = u.agent.robot.get_qpos().clone()
        qpos[0, :7] = torch.tensor(rng.uniform(-1.5, 1.5, 7), dtype=torch.float32)
        u.agent.robot.set_qpos(qpos)
        T_sim = u.agent.tcp_pose7_base()[0].numpy()
        T = chain.fk(qpos[:, :7])[0].numpy()
        assert np.abs(T[:3, 3] - T_sim[:3]).max() < 1e-5
    env.close()
