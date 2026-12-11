"""Helpers shared by the Diffusion Policy scripts: the action label, action normalisation, the action wrapper of
the evaluation environments, and the seeded evaluation on fresh episodes.

Label (built by make_data.py from the datasets' per-step quantities):
  cmd    (8)  [commanded joint target (7, rad), commanded pad gap (m)], executed as is in pd_joint_pos.
Normalisation: the ManiSkill Diffusion Policy agent predicts actions in [-1, 1] (clip_sample=True, and it asserts
an action space of [-1, 1]); each label dimension is mapped linearly from [min, max] of the training labels to
[-1, 1] (a dimension with max - min < 1e-6 gets a range of 1e-6); the wrapper maps the policy's output back.
"""

from __future__ import annotations

import math

import numpy as np

LABELS = {
    "cmd": {"fields": ("cmd_joint_target", "cmd_gripper_gap"), "control_mode": "pd_joint_pos", "dim": 8},
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def label_to_env_action(labels: str, a: np.ndarray) -> np.ndarray:
    """One un-normalised label (A,) -> the action of the label's control mode (8,)."""
    if labels != "cmd":
        raise ValueError(f"unknown label {labels!r}")
    return np.asarray(a, dtype=np.float32)


class Normalizer:
    def __init__(self, lo: np.ndarray, hi: np.ndarray):
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = np.asarray(hi, dtype=np.float64)
        self.scale = np.maximum(self.hi - self.lo, 1e-6) / 2.0
        self.mid = (self.hi + self.lo) / 2.0

    @classmethod
    def fit(cls, actions: list[np.ndarray]) -> "Normalizer":
        a = np.concatenate(actions, axis=0)
        return cls(a.min(0), a.max(0))

    def normalize(self, a: np.ndarray) -> np.ndarray:
        return ((a - self.mid) / self.scale).astype(np.float32)

    def unnormalize(self, a: np.ndarray) -> np.ndarray:
        return (np.asarray(a, dtype=np.float64) * self.scale + self.mid)

    def to_dict(self) -> dict:
        return {"lo": self.lo.tolist(), "hi": self.hi.tolist()}


def make_action_wrapper(labels: str, norm: Normalizer):
    import gymnasium as gym

    class DPAction(gym.ActionWrapper):
        """Policy action in [-1, 1]^A -> label units -> the control mode's action."""

        def __init__(self, env):
            super().__init__(env)
            self.action_space = gym.spaces.Box(-1.0, 1.0, (LABELS[labels]["dim"],), np.float32)

        def action(self, act):
            a = np.asarray(act, dtype=np.float64).reshape(-1)
            return label_to_env_action(labels, norm.unnormalize(np.clip(a, -1.0, 1.0)))[None]

    return DPAction


def make_env_thunk(env_id: str, env_kwargs: dict, labels: str, norm: Normalizer, obs_horizon: int,
                   obs_wrappers: tuple = (), **make_kwargs):
    """One CPU evaluation environment as ManiSkill's diffusion_policy make_eval_envs builds it (task env ->
    wrappers -> FrameStack -> CPUGymWrapper), plus the action wrapper."""

    def thunk():
        import gymnasium as gym

        import mani_skill.envs  # noqa: F401
        from mani_skill.utils.wrappers import CPUGymWrapper, FrameStack

        import datagen.tasks  # noqa: F401

        kw = dict(env_kwargs)
        kw.update(control_mode=LABELS[labels]["control_mode"], sim_backend="physx_cpu")
        kw.update(make_kwargs)
        env = gym.make(env_id, **kw)
        for w in obs_wrappers:
            env = w(env)
        env = make_action_wrapper(labels, norm)(env)
        env = FrameStack(env, num_stack=obs_horizon)
        env = CPUGymWrapper(env, ignore_terminations=True, record_metrics=False)
        # CPUGymWrapper copies the BASE env's spaces (FrameStack updates the base env's observation space, the action
        # wrapper does not): expose the policy's normalised action space
        env.action_space = gym.spaces.Box(-1.0, 1.0, (LABELS[labels]["dim"],), np.float32)
        return env

    return thunk


def evaluate_seeds(agent, envs, seeds: list[int], T: int, device, reset_options: dict, to_obs=None,
                   objects_fn=None) -> list[dict]:
    """Fresh episodes with the given seeds, len(envs) at a time; each runs exactly T steps (the task's limit;
    the environments are created with that limit, nothing is stepped after it), then all are reset with the next
    seeds. success_once = the task's success predicate held at some step; success_at_end = at step T.
    objects_fn(envs) -> per-environment object name after a reset (bowl task), or None."""
    import torch

    n_env = envs.num_envs
    rows = []
    for k in range(0, len(seeds), n_env):
        batch = list(seeds[k:k + n_env])
        pad = batch + [batch[-1] + 1_000_000 + j for j in range(n_env - len(batch))]
        obs, info = envs.reset(seed=pad, options=dict(reset_options))
        objs = objects_fn(envs) if objects_fn is not None else [None] * n_env
        once = np.zeros(n_env, dtype=bool)
        first = np.full(n_env, -1)
        t = 0
        while t < T:
            o = to_obs(obs) if to_obs is not None else torch.as_tensor(obs, dtype=torch.float32, device=device)
            with torch.no_grad():
                act = agent.get_action(o).cpu().numpy()
            for i in range(act.shape[1]):
                obs, _, _, _, info = envs.step(act[:, i])
                t += 1
                s = np.asarray(info["success"], dtype=bool).reshape(n_env)
                first = np.where(s & ~once, t, first)
                once |= s
                if t >= T:
                    break
        end = np.asarray(info["success"], dtype=bool).reshape(n_env)
        for i, sd in enumerate(batch):
            rows.append({"seed": int(sd), "success_once": bool(once[i]), "success_at_end": bool(end[i]),
                         "first_success_step": int(first[i]), "object": objs[i]})
    return rows


def bowl_objects(envs) -> list[str]:
    from datagen.tasks.put_in_bowl import OBJECT_NAMES

    return [OBJECT_NAMES[ids[0]] for ids in envs.get_attr("model_ids")]


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    k = sum(r["success_once"] for r in rows)
    out = {"n": n, "success_once": k / n if n else float("nan"), "success_once_wilson95": wilson(k, n),
           "success_at_end": sum(r["success_at_end"] for r in rows) / n if n else float("nan"),
           "success_at_end_wilson95": wilson(sum(r["success_at_end"] for r in rows), n)}
    if rows and rows[0].get("object") is not None:
        objs = sorted({r["object"] for r in rows})
        out["by_object"] = {o: {"n": sum(r["object"] == o for r in rows),
                                "success_once": float(np.mean([r["success_once"] for r in rows if r["object"] == o]))}
                            for o in objs}
    return out
