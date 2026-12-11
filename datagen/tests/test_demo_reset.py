"""datagen/rl/demo_reset.py: demo-state resets on the GPU backend (the backend PPO trains on).

SAPIEN enables GPU PhysX only before any other PhysX use in a process, and the other test files of this suite use
the CPU backend first. The check therefore runs in a fresh interpreter (`python -m datagen.tests.test_demo_reset`),
started by the pytest test below, so the whole suite passes in one pytest invocation.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import pytest
import torch

MASTER = pathlib.Path(os.environ.get("DG_TRAJ", "/nonexistent")) / "analytical/EnlightPutInBowl-v1/bowl_L0.h5"
pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU backend"),
              pytest.mark.skipif(not MASTER.exists(), reason="needs the analytical L0 master recording")]


def _min_dist(bank: torch.Tensor, row: torch.Tensor) -> float:
    return float((bank - row[None]).abs().max(dim=1).values.min())


def test_demo_state_reset_sets_selected_rows_only_and_steps():
    root = pathlib.Path(__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH=f"{root}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    r = subprocess.run([sys.executable, "-m", "datagen.tests.test_demo_reset"], cwd=root, env=env,
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0 and "DEMO_RESET_CHECK_OK" in r.stdout, (r.stdout[-3000:], r.stderr[-3000:])


def _check() -> None:
    import gymnasium as gym

    import mani_skill.envs  # noqa: F401

    import datagen.tasks  # noqa: F401
    from datagen.rl.demo_reset import DemoStateResetter, _get

    env = gym.make("EnlightPutInBowl-v1", num_envs=4, obs_mode="state", control_mode="pd_ee_delta_pose_envelope",
                   sim_backend="physx_cuda", level="L0", reward_version=2)
    u = env.unwrapped
    try:
        env.reset(seed=0)
        r = DemoStateResetter(u, str(MASTER), frac=1.0, seed=0, max_episodes=3)
        assert r.n_episodes == 3 and r.n_states > 100
        before = u.get_state_dict()
        obs = r.apply(torch.tensor([True, False, True, False]))
        after = u.get_state_dict()
        assert obs is not None and obs.shape[0] == 4 and torch.isfinite(obs).all()
        for key in r.bank:  # untouched environments keep their state
            assert torch.allclose(_get(before, key)[[1, 3]], _get(after, key)[[1, 3]], atol=1e-5), key
        for i in (0, 2):  # selected environments are at a recorded state: object, robot joints, gripper command
            assert _min_dist(r.bank["actors/object"][:, :7], after["actors"]["object"][i, :7]) < 1e-4
            art = next(iter(after["articulations"]))
            assert _min_dist(r.bank[f"articulations/{art}"][:, 13:26], after["articulations"][art][i, 13:26]) < 1e-4
            assert _min_dist(r.bank["controller/gripper/gap_command"][:, None], after["controller"]["gripper"]["gap_command"][i:i + 1]) < 1e-6
        arm = u.agent.controller.controllers["arm"]
        assert torch.allclose(arm._target_qpos[[0, 2]], arm.qpos[[0, 2]], atol=1e-5)  # arm target reset at the new pose
        assert (u.elapsed_steps == 0).all()  # a full episode starts at the demonstration state
        for _ in range(3):
            obs, rew, term, trunc, info = env.step(torch.zeros(env.action_space.shape, device=u.device))
        assert torch.isfinite(obs).all() and torch.isfinite(rew).all()
    finally:
        env.close()


if __name__ == "__main__":
    _check()
    print("DEMO_RESET_CHECK_OK")
