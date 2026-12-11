"""RL bootstrapped from the analytical demonstrations by demo-state resets.

A fraction of the training environments that reset start from a state of an analytical demonstration instead of the
task's reset distribution: the same task, the simulator state (actors and the robot: poses, joint positions and
velocities) and the gripper controller's state (commanded and ramped pad gap) of one recorded step, drawn uniformly
over all steps of all demonstrations. This is the state-reset idea of reverse-curriculum methods such as RFCL
(ManiSkill's examples/baselines/rfcl), without its curriculum: the policy also starts from carrying and releasing
states, which a policy that never releases does not reach on its own.

What is kept from the fresh reset, not copied from the demonstration:
  - the arm controller: the demonstrations were recorded in pd_joint_pos and the policy acts in
    pd_ee_delta_pose_envelope; the arm controller is reset at the new configuration (its target = the new pose),
    as after any reset;
  - the task state (success streak 0, elapsed steps 0, no previous action): a full episode starts at the
    demonstration's state.
Evaluation environments never use demo-state resets (policies are evaluated from the task's own resets).

The state is set with a full-state round trip (get_state_dict of every environment, the selected rows replaced,
set_state_dict without env_idx), because ManiSkill 3.0.1's partial set expects one row per selected environment
while the task's controller and task state expect full rows.
"""

from __future__ import annotations

import h5py
import numpy as np
import torch


def _leaves(prefix: str, g: h5py.Group, out: dict) -> None:
    for k, v in g.items():
        key = f"{prefix}/{k}" if prefix else k
        if isinstance(v, h5py.Group):
            _leaves(key, v, out)
        else:
            out.setdefault(key, []).append(np.asarray(v[()], dtype=np.float32))


def _get(d: dict, path: str):
    for k in path.split("/"):
        d = d[k]
    return d


class DemoStateResetter:
    COPIED = ("actors/", "articulations/", "controller/gripper/")

    def __init__(self, base_env, path: str, frac: float, seed: int = 0, max_episodes: int | None = None):
        self.env = base_env
        self.frac = float(frac)
        self.device = base_env.device
        self.rng = torch.Generator(device="cpu").manual_seed(seed)
        leaves: dict[str, list[np.ndarray]] = {}
        lengths = []
        with h5py.File(path, "r") as f:
            keys = sorted((k for k in f.keys() if k.startswith("traj_")), key=lambda k: int(k.split("_")[1]))
            for k in keys[:max_episodes]:
                g = f[k]["env_states"]
                before = {key: len(v) for key, v in leaves.items()}
                _leaves("", g, leaves)
                lengths.append(int(next(iter(g["actors"].values())).shape[0]))
                assert all(len(v) == before.get(key, 0) + 1 for key, v in leaves.items())
        cur = self.env.get_state_dict()
        self.bank = {}
        for key, arrs in leaves.items():
            if not key.startswith(self.COPIED):
                continue
            target = _get(cur, key)
            a = np.concatenate([x.reshape(len(x), -1) if x.ndim > 1 else x[:, None] for x in arrs])
            a = a.reshape((len(a),) + tuple(target.shape[1:]))
            self.bank[key] = torch.as_tensor(a, device=self.device, dtype=target.dtype)
        missing = [k for k in self._paths(cur) if k.startswith(self.COPIED) and k not in self.bank]
        if missing:
            raise ValueError(f"demonstration states lack {missing}")
        self.n_states = int(next(iter(self.bank.values())).shape[0])
        self.n_episodes = len(lengths)
        self.applied = 0

    @staticmethod
    def _paths(d: dict, prefix: str = "") -> list[str]:
        out = []
        for k, v in d.items():
            key = f"{prefix}/{k}" if prefix else k
            out += DemoStateResetter._paths(v, key) if isinstance(v, dict) else [key]
        return out

    def apply(self, reset_mask: torch.Tensor):
        """reset_mask: bool (N,), the environments that have just been reset. Returns the new observations of every
        environment if some were set to a demonstration state, else None."""
        reset_mask = torch.as_tensor(reset_mask, device="cpu").bool()
        draw = torch.rand(len(reset_mask), generator=self.rng) < self.frac
        sel = torch.nonzero(reset_mask & draw).flatten()
        if len(sel) == 0:
            return None
        idx = torch.randint(0, self.n_states, (len(sel),), generator=self.rng).to(self.device)
        sel_d = sel.to(self.device)
        state = self.env.get_state_dict()
        for key, bank in self.bank.items():
            leaf = _get(state, key)
            leaf[sel_d] = bank[idx]
        self.env.set_state_dict(state)
        arm = self.env.agent.controller.controllers["arm"]
        prev = self.env.scene._reset_mask.clone()
        mask = torch.zeros_like(prev)
        mask[sel.to(prev.device)] = True
        self.env.scene._reset_mask = mask
        try:
            arm.reset()
        finally:
            self.env.scene._reset_mask = prev
        self.applied += len(sel)
        return self.env.get_obs()
