"""Per-step log of an episode batch, shared by every gallery collector.

After the reset and after every control step it records, for each of the N parallel environments of a ManiSkill task
env (GPU batch or a single CPU env):
  - every boolean condition of the task's success predicate and every stage flag, as the task's own evaluate()
    returned them in the step's info (never recomputed here), and the success streak;
  - what the outcome classes need: object and bowl position and speed, drawer opening, commanded and measured pad gap,
    tool pose and speed, the largest arm joint speed, and the contact force (norm, N) between the bodies that matter
    (object, bowl, drawer, cabinet, table, finger tips, gripper base, other robot links);
  - the full simulator state (env.get_state_dict(), flattened; the task adds the controller and task state), so that the
    episode can be re-rendered exactly by setting the states one by one.
Speeds are displacement per control step x control rate (the instantaneous body velocity reflects only the last physics
sub-step), as datagen/rl/diag_work_area.py.
Contacts: ManiSkill's pairwise contact force, on the GPU through its pairwise queries, on the CPU from one contact list
per step with ManiSkill's own helpers (sapien_utils.get_pairwise_contacts / compute_total_impulse, divided by the
physics time step, as ManiSkillScene.get_pairwise_contact_forces does).
u.agent and u.table_scene are rebuilt by every reset with reconfigure=True: they are read from u at every call.
"""

from __future__ import annotations

import numpy as np
import torch

BOWL_FLAGS = ("success", "success_now", "obj_in_bowl", "obj_rests_in_bowl", "is_grasped", "grasp_valid",
              "gripper_open", "gripper_clear", "is_robot_static")
DRAWER_FLAGS = ("success", "success_now", "drawer_closed", "is_robot_static")
TOUCH_N = 1e-3  # N: the tasks' own contact threshold (touch_bowl, touch_table, gripper-object contact)
FAR_M = 0.5  # the PPO evaluation's object_left_work_area (datagen/rl/eval_policy.py)
BELOW_M = -0.05

BOWL_PAIRS = (("obj", "bowl"), ("obj", "table"), ("obj", "tips"), ("obj", "gbase"), ("obj", "links"),
              ("bowl", "table"), ("bowl", "tips"), ("bowl", "gbase"), ("bowl", "links"))
DRAWER_PAIRS = (("drawer", "tips"), ("drawer", "gbase"), ("drawer", "links"),
                ("cabinet", "tips"), ("cabinet", "gbase"), ("cabinet", "links"))
# The contact force VECTORS the bowl task's evaluate() reads, in its argument order, exactly as
# ManiSkillScene.get_pairwise_contact_forces returns them (dtype kept): with these and a restored state, the task's own
# evaluate() recomputes every flag (datagen/gallery/render.py, flag check). The drawer task's evaluate() reads none.
BOWL_VECTORS = (("obj", "bowl"), ("obj", "table"), ("tip1", "obj"), ("tip2", "obj"), ("gbase", "obj"))


def named_bodies(u) -> dict:
    a = u.agent
    return {"obj": u.obj, "bowl": u.bowl, "table": u.table_scene.table, "tip1": a.finger1_link,
            "tip2": a.finger2_link, "gbase": a.gripper_base}


def task_of(u) -> str:
    return "bowl" if hasattr(u, "bowl") else "drawer"


def flatten_state(sd: dict) -> tuple[np.ndarray, list]:
    """Nested state dict of (N, ...) tensors -> (N, D) float32 and the layout [(path, per-env shape)]."""
    cols, layout = [], []

    def walk(d, pre):
        for k in d:
            v = d[k]
            if isinstance(v, dict):
                walk(v, pre + (k,))
            else:
                a = v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
                n = a.shape[0]
                cols.append(a.reshape(n, -1).astype(np.float32))
                layout.append(("/".join(pre + (k,)), list(a.shape[1:])))

    walk(sd, ())
    return np.concatenate(cols, axis=1), layout


def unflatten_state(vec: np.ndarray, layout: list, device="cpu") -> dict:
    """(D,) -> nested dict of (1, ...) tensors (the layout of flatten_state)."""
    out: dict = {}
    o = 0
    for path, shape in layout:
        k = int(np.prod(shape)) if shape else 1
        t = torch.as_tensor(np.asarray(vec[o:o + k], dtype=np.float32).reshape([1] + list(shape)), device=device)
        o += k
        d = out
        parts = path.split("/")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = t
    assert o == len(vec), (o, len(vec))
    return out


def _robot_groups(u):
    a = u.agent
    tips = [a.finger1_link, a.finger2_link]
    gbase = [a.gripper_base]
    special = {l.name for l in tips + gbase}
    links = [l for l in a.robot.get_links()
             if l.name not in special and len(l._bodies[0].get_collision_shapes()) > 0]
    return {"tips": tips, "gbase": gbase, "links": links}


def _bodies(u) -> dict:
    g = _robot_groups(u)
    b = {"table": [u.table_scene.table]}
    if task_of(u) == "bowl":
        b.update(obj=[u.obj], bowl=[u.bowl])
    else:
        b.update(drawer=[u.drawer_link], cabinet=[u.cabinet_link])
    b.update(g)
    return b


def contact_forces(u, pairs) -> dict[str, np.ndarray]:
    """Norm of the summed pairwise contact force (N) for every (group, group) pair, (num_envs,) each. A group is a
    list of bodies; the force of a pair of groups is the sum of the norms over its body pairs."""
    groups = _bodies(u)
    out = {}
    if u.gpu_sim_enabled:
        for a, b in pairs:
            f = torch.zeros(u.num_envs, device=u.device)
            for x in groups[a]:
                for y in groups[b]:
                    f = f + torch.linalg.norm(u.scene.get_pairwise_contact_forces(x, y), dim=1)
            out[f"c_{a}_{b}"] = f.cpu().numpy().astype(np.float32)
        return out
    from mani_skill.utils import sapien_utils

    contacts = u.scene.px.get_contacts()
    dt = u.scene.px.timestep

    def ent(x):
        return x._bodies[0].entity

    for a, b in pairs:
        f = 0.0
        for x in groups[a]:
            for y in groups[b]:
                imp = sapien_utils.compute_total_impulse(sapien_utils.get_pairwise_contacts(contacts, ent(x), ent(y)))
                f += float(np.linalg.norm(imp / dt))
        out[f"c_{a}_{b}"] = np.array([f], dtype=np.float32)
    return out


def _np(x) -> np.ndarray:
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


class StepLog:
    """Collects the per-step records of N environments from one reset to the end of the episode batch."""

    def __init__(self, u):
        self.task = task_of(u)
        self.flags = BOWL_FLAGS if self.task == "bowl" else DRAWER_FLAGS
        self.pairs = BOWL_PAIRS if self.task == "bowl" else DRAWER_PAIRS
        self.hz = float(u.control_freq)
        self.layout = None

    # ------------------------------------------------------------------ reset
    def start(self, u) -> None:
        self.steps: list[dict] = []
        n = u.num_envs
        st, self.layout = flatten_state(u.get_state_dict())
        self.states = [st]
        self.prev = self._positions(u)
        self.reset_pos = {k: v.copy() for k, v in self.prev.items()}
        m = {"tcp0": _np(u.agent.tcp_pose7_base()).astype(np.float32)}
        if self.task == "bowl":
            m.update(object_id=list(u.model_ids), obj_min_width=_np(u.obj_min_width).astype(np.float32),
                     obj_rest_z=_np(u.obj_rest_z).astype(np.float32), obj_reach=_np(u.obj_reach).astype(np.float32),
                     bowl_rest_z=np.full(n, u.bowl_rest_z, np.float32), bowl_height=np.full(n, u.bowl_height, np.float32),
                     bowl_radius=np.full(n, u.bowl_radius, np.float32))
        else:
            m.update(unit_sizes=np.asarray(u.unit_sizes, np.float32), init_opening=_np(u.init_opening).astype(np.float32))
        try:
            m["instruction"] = u.instructions()
        except Exception:  # noqa: BLE001
            m["instruction"] = [""] * n
        self.meta0 = m

    def _positions(self, u) -> dict[str, np.ndarray]:
        p = {"tcp": _np(u.agent.tcp_pose.p).astype(np.float64)}
        if self.task == "bowl":
            p.update(obj=_np(u.obj.pose.p).astype(np.float64), bowl=_np(u.bowl.pose.p).astype(np.float64))
        return p

    # ------------------------------------------------------------------ step
    def record(self, u, info: dict) -> None:
        r: dict[str, np.ndarray] = {}
        for k in self.flags:
            r[k] = _np(info[k]).astype(bool).reshape(-1)
        r["streak"] = _np(info["success_streak"]).astype(np.int16).reshape(-1)
        pos = self._positions(u)
        for k, v in pos.items():
            r[f"{k}_speed"] = (np.linalg.norm(v - self.prev[k], axis=1) * self.hz).astype(np.float32)
        self.prev = pos
        r["tcp"] = _np(u.agent.tcp_pose7_base()).astype(np.float32)
        r["qvel_max"] = np.abs(_np(u.agent.arm_qvel)).max(axis=1).astype(np.float32)
        r["gap"] = _np(u.agent.gripper_width).astype(np.float32).reshape(-1)
        g = u.agent.controller.controllers["gripper"].get_state()
        r["gap_cmd"] = _np(g["gap_command"]).astype(np.float32).reshape(-1)
        if self.task == "bowl":
            op, bp = pos["obj"], pos["bowl"]
            r["obj_p"] = op.astype(np.float32)
            r["bowl_p"] = bp.astype(np.float32)
            r["obj_bowl_xy"] = np.linalg.norm(op[:, :2] - bp[:, :2], axis=1).astype(np.float32)
            r["left_work_area"] = (r["obj_bowl_xy"] > FAR_M) | (op[:, 2] < BELOW_M)
            r["tcp_obj_dist"] = np.linalg.norm(pos["tcp"] - op, axis=1).astype(np.float32)
        else:
            r["opening"] = _np(u.opening).astype(np.float32).reshape(-1)
            r["tcp_push_dist"] = _np(torch.linalg.norm(u.push_tcp_pos() - u.agent.tcp_pose.p, dim=1)).astype(np.float32)
        r.update(contact_forces(u, self.pairs))
        if self.task == "bowl":
            nb = named_bodies(u)
            for x, y in BOWL_VECTORS:
                f = u.scene.get_pairwise_contact_forces(nb[x], nb[y])
                self.vec_dtype = str(f.dtype).replace("torch.", "")
                r[f"f_{x}_{y}"] = _np(f).astype(np.float64).reshape(-1, 3)
        self.steps.append(r)
        st, layout = flatten_state(u.get_state_dict())
        assert layout == self.layout
        self.states.append(st)

    # ------------------------------------------------------------------ output
    def _stacked(self):
        if getattr(self, "_cache_len", None) != len(self.steps):
            self._cache = {k: np.stack([s[k] for s in self.steps], axis=1) for k in self.steps[0]} if self.steps else {}
            self._cache_states = np.stack(self.states, axis=1)  # (N, T + 1, D)
            self._cache_len = len(self.steps)
        return self._cache, self._cache_states

    def episode(self, i: int, length: int | None = None) -> dict:
        """Arrays of environment i: per-step records (T, ...), states (T + 1, D), reset positions and metadata."""
        steps, states = self._stacked()
        T = len(self.steps) if length is None else length
        out = {k: v[i, :T] for k, v in steps.items()}
        out["state"] = states[i, :T + 1]
        for k, v in self.reset_pos.items():
            out[f"{k}_p0"] = v[i].astype(np.float32)
        for k, v in self.meta0.items():
            out[f"meta_{k}"] = v[i] if not isinstance(v, list) else np.array(v[i])
        if hasattr(self, "vec_dtype"):
            out["meta_vec_dtype"] = np.array(self.vec_dtype)
        return out


PLUS_ONE = ("state", "obs_md5")


def stack_episodes(eps: list[dict]) -> dict:
    """Episodes (from StepLog.episode) -> padded arrays: per-step (E, Tmax, ...), state (E, Tmax + 1, D), length (E,).
    Beyond an episode's length the per-step arrays are zero / False and the states zero."""
    E = len(eps)
    lengths = np.array([len(e["state"]) - 1 for e in eps], dtype=np.int32)
    Tm = int(lengths.max())
    tmpl = next(e for e in eps if len(e["state"]) > 1)  # an episode with at least one step: the per-step keys
    out = {"length": lengths}
    for k, v0 in tmpl.items():
        v0 = np.asarray(v0)
        if k in PLUS_ONE:  # one entry per frame: the reset and every step
            a = np.zeros((E, Tm + 1) + v0.shape[1:], dtype=v0.dtype)
            for j, e in enumerate(eps):
                a[j, :len(e[k])] = e[k]
        elif k.startswith("meta_") or k.endswith("_p0") or v0.ndim == 0:
            a = np.stack([np.asarray(e[k]) for e in eps])
        else:
            a = np.zeros((E, Tm) + v0.shape[1:], dtype=v0.dtype)
            for j, e in enumerate(eps):
                if k in e and len(e[k]):
                    a[j, :len(e[k])] = e[k]
        out[k] = a
    return out
