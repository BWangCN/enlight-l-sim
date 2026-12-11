"""Shared pieces of the data generators (analytical and reinforcement learning).

Speed. The bridge's SafetyEnvelope clips every command relative to the MEASURED tool pose: at most
min(max_translation_per_cmd, max_linear_vel * dt) = 16.7 mm and min(max_rotation_per_cmd, max_angular_vel * dt)
= 0.067 rad per 15 Hz command (bridge/configs/safety_cell.yaml). The simulated arm follows its target with a
first-order lag of alpha = 0.65 per control step (robot check d), so a target moving d per step leads the measured
pose by about d / alpha. Commands therefore move the tool at most V_CMD_MAX = 0.15 m/s (10 mm per step, lead
about 15.4 mm) and W_CMD_MAX = 0.5 rad/s (0.033 rad per step, lead about 0.051 rad). Every recorded step is
checked afterwards with the bridge's own SafetyEnvelope (envelope_violations): an episode that it would clip
is dropped: the envelope limits are hard limits on generated data.
"""

from __future__ import annotations

import collections
import dataclasses
import logging
import subprocess

import numpy as np

from mani_skill.utils import common
from mani_skill.utils.io_utils import dump_json
from mani_skill.utils.wrappers.record import RecordEpisode

from datagen import config as C

V_CMD_MAX = 0.15  # m/s, commanded tool speed
W_CMD_MAX = 0.50  # rad/s, commanded tool rotation speed
RAMP_STEPS = 3.0  # control steps to reach full speed (trapezoidal profile)


def git_commit() -> str:
    out = subprocess.run(["git", "-C", str(C.REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(C.REPO), "status", "--porcelain", "datagen"], capture_output=True, text=True).stdout.strip()
    return out + ("-dirty" if dirty else "")


def quat_angle(q1: np.ndarray, q2: np.ndarray) -> float:
    d = abs(float(np.dot(q1, q2)) / (np.linalg.norm(q1) * np.linalg.norm(q2)))
    return 2.0 * float(np.arccos(min(1.0, d)))


class Kinematics:
    """Forward kinematics of grav_tcp in the base frame with the planner's pinocchio model (planning URDF =
    the simulated robot's kinematics; the root link is the Enlight base)."""

    def __init__(self, planner):
        self.pm = planner.pinocchio_model
        self.link = planner.move_group_link_id
        self.n = len(planner.user_joint_names)

    def arm_limits(self) -> tuple[np.ndarray, np.ndarray]:
        lim = [np.asarray(x, dtype=float).reshape(-1, 2) for x in self.pm.get_joint_limits()][:7]
        lim = np.concatenate(lim, axis=0)
        return lim[:, 0], lim[:, 1]

    def ik_near(self, target: np.ndarray, q_seed: np.ndarray, iters: int = 50, damping: float = 1e-3,
                tol_p: float = 1e-5, tol_r: float = 1e-4) -> np.ndarray | None:
        """Arm joints (7) that put grav_tcp at `target` ([x, y, z, qw, qx, qy, qz], base frame), by damped least
        squares from q_seed with a numerical Jacobian (follows the solution branch of the seed). None if it does
        not converge."""
        from transforms3d.axangles import mat2axangle
        from transforms3d.quaternions import quat2mat

        Rt = quat2mat(target[3:])

        def err(pose):
            ax, ang = mat2axangle(Rt @ quat2mat(pose[3:]).T)
            return np.concatenate([target[:3] - pose[:3], np.asarray(ax) * ang])

        q = np.asarray(q_seed, dtype=float).copy()
        h = 1e-6
        for _ in range(iters):
            cur = self.tcp_base(q)
            e = err(cur)
            if np.linalg.norm(e[:3]) < tol_p and np.linalg.norm(e[3:]) < tol_r:
                return q
            J = np.empty((6, 7))
            for j in range(7):
                q2 = q.copy()
                q2[j] += h
                J[:, j] = (e - err(self.tcp_base(q2))) / h  # d(pose)/dq = -d(err)/dq
            q = q + J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6), e)
        return None

    def tcp_base(self, q: np.ndarray) -> np.ndarray:
        qf = np.zeros(self.n)
        qf[: len(q)] = q
        self.pm.compute_forward_kinematics(qf)
        pose = np.asarray(self.pm.get_link_pose(self.link), dtype=float).copy()  # [x, y, z, qw, qx, qy, qz]
        if pose[3] < 0:
            pose[3:] = -pose[3:]
        return pose


def slerp(q0: np.ndarray, q1: np.ndarray, s: float) -> np.ndarray:
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + s * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - s) * th) * q0 + np.sin(s * th) * q1) / np.sin(th)


def trapezoid_progress(total: float, ramp: float = RAMP_STEPS) -> np.ndarray:
    """Cumulative progress at control steps 1..N for a move of `total` units at full rate 1 unit per step,
    reached after `ramp` steps (linear ramps up and down). Ends exactly at `total`."""
    if total <= 1e-9:
        return np.zeros(0)
    a = 1.0 / ramp
    if total >= ramp:  # accelerate, cruise, decelerate
        t_acc, rate = ramp, 1.0
        T = total + ramp
    else:  # triangle
        rate = np.sqrt(total * a)
        t_acc = rate / a
        T = 2 * t_acc
    d_acc = 0.5 * rate * t_acc
    N = int(np.ceil(T - 1e-9))
    t = np.arange(1, N + 1) * (T / N)
    s = np.where(t <= t_acc, 0.5 * a * t**2,
                 np.where(t <= T - t_acc, d_acc + rate * (t - t_acc), total - 0.5 * a * np.maximum(T - t, 0.0) ** 2))
    s[-1] = total
    return s


def retime(kin: Kinematics, path: np.ndarray, dt: float, v_max: float, w_max: float, ramp: float = RAMP_STEPS) -> np.ndarray:
    """Joint targets, one per control step, that move the tool along `path` (K x 7 arm joint positions,
    dense) with at most v_max (m/s) and w_max (rad/s), trapezoidal in the tool's own path length."""
    path = np.asarray(path, dtype=float)
    if len(path) < 2:
        return path[-1:].copy()
    poses = np.stack([kin.tcp_base(q) for q in path])
    dp = np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1) / (v_max * dt)
    dr = np.array([quat_angle(poses[k, 3:], poses[k + 1, 3:]) for k in range(len(path) - 1)]) / (w_max * dt)
    dq = np.abs(np.diff(path, axis=0)).max(axis=1) / (1.0 * dt)  # joint speed below 1 rad/s as well
    seg = np.maximum(np.maximum(dp, dr), dq)
    S = np.concatenate([[0.0], np.cumsum(seg)])
    prog = trapezoid_progress(float(S[-1]), ramp)
    if len(prog) == 0:
        return path[-1:].copy()
    k = np.clip(np.searchsorted(S, prog, side="right") - 1, 0, len(path) - 2)
    f = np.where(seg[k] > 0, (prog - S[k]) / np.maximum(seg[k], 1e-12), 1.0)
    out = path[k] + np.clip(f, 0, 1)[:, None] * (path[k + 1] - path[k])
    out[-1] = path[-1]
    return out


def envelope_violations(meas_tcp: np.ndarray, cmd_tcp: np.ndarray, cmd_gap: np.ndarray, dt: float) -> list:
    """Steps that the bridge's SafetyEnvelope (bridge/core/safety.py, cell config) would clip: command t
    against the tool pose measured when it is sent (observation t). Returns [(t, [(kind, requested,
    allowed), ...]), ...]."""
    from bridge.core.safety import SafetyEnvelope

    cfg = dataclasses.replace(C.safety_config(), on_violation="clamp")
    env = SafetyEnvelope(cfg)
    logging.getLogger("bridge.core.safety").setLevel(logging.ERROR)
    out = []
    for t in range(len(cmd_tcp)):
        _, _, v = env.apply(np.asarray(meas_tcp[t], float), np.asarray(cmd_tcp[t], float), float(cmd_gap[t]), dt)
        if v:
            out.append((t, [(x.kind, round(x.requested, 5), round(x.allowed, 5)) for x in v]))
    return out


def envelope_margins(meas_tcp: np.ndarray, cmd_tcp: np.ndarray) -> dict:
    """Largest command-to-measured distance of an episode (translation m, rotation rad): how close the
    commands came to the SafetyEnvelope's per-command limits."""
    meas_tcp, cmd_tcp = np.asarray(meas_tcp, float), np.asarray(cmd_tcp, float)
    dp = np.linalg.norm(cmd_tcp[:, :3] - meas_tcp[:, :3], axis=1)
    dr = np.array([quat_angle(a[3:], b[3:]) for a, b in zip(meas_tcp, cmd_tcp)])
    return {"max_translation": float(dp.max()), "max_rotation": float(dr.max())}


def joint_limit_violations(kin: "Kinematics", q: np.ndarray, tol: float = 1e-3) -> list:
    """Steps whose arm joint positions leave the bridge's soft joint limits (the planning URDF's limits,
    written from flexiv_description config/Enlight-L/joint_limits.yaml by make_enlight_assets.py)."""
    lo, hi = kin.arm_limits()
    bad = np.nonzero(np.any((q < lo - tol) | (q > hi + tol), axis=1))[0]
    return [int(t) for t in bad]


class DatagenRecorder(RecordEpisode):
    """RecordEpisode (ManiSkill's layout, so replay_trajectory.py --use-env-states works on the files) plus,
    per kept episode, the per-step extras the dataset needs that are not part of the simulator state (group
    `extras`: e.g. the commanded tool pose) and the episode metadata (merged into the episode's JSON entry).
    Call flush_trajectory(save=keep) after every episode."""

    def __init__(self, env, output_dir: str, trajectory_name: str, source_type: str, source_desc: str):
        super().__init__(env, output_dir=output_dir, trajectory_name=trajectory_name, save_video=False,
                         source_type=source_type, source_desc=source_desc, record_reward=True,
                         record_env_state=True, save_on_reset=True)
        self.step_extras: dict[str, list] = collections.defaultdict(list)
        self.episode_meta: dict = {}

    def add_step_extras(self, **kw) -> None:
        for k, v in kw.items():
            self.step_extras[k].append(np.asarray(v))

    def flush_trajectory(self, verbose=False, ignore_empty_transition=True, env_idxs_to_flush=None, save=True):
        before = self._episode_id
        super().flush_trajectory(verbose=verbose, ignore_empty_transition=ignore_empty_transition,
                                 env_idxs_to_flush=env_idxs_to_flush, save=save)
        if save and self._episode_id != before:
            grp = self._h5_file[f"traj_{self._episode_id}"].create_group("extras")
            n = len(self._h5_file[f"traj_{self._episode_id}"]["actions"])
            for k, v in self.step_extras.items():
                arr = np.stack(v)
                assert len(arr) == n, (k, len(arr), n)
                grp.create_dataset(k, data=arr)
            self._json_data["episodes"][-1].update(common.to_numpy(self.episode_meta))
            dump_json(self._json_path, self._json_data, indent=2)
        self.step_extras = collections.defaultdict(list)
        self.episode_meta = {}


ARM_LINKS = ("base_link", "link1", "link2", "link3", "link4", "link5", "link6", "link7")


def robot_self_contacts(env, min_impulse: float = 1e-6) -> list[tuple[str, str]]:
    """Contacts between two links of the robot at the last physics step (CPU backend), except contacts between
    two links of the gripper (its pads touch each other when it closes on nothing): [(link, link), ...]."""
    u = env.unwrapped
    names = {link.name for link in u.agent.robot.get_links()}
    out = []
    for c in u.scene.get_contacts():
        a, b = c.bodies[0].entity.name, c.bodies[1].entity.name
        if a in names and b in names and (a in ARM_LINKS or b in ARM_LINKS):
            imp = sum(np.linalg.norm(p.impulse) for p in c.points)
            if imp > min_impulse:
                out.append((a, b))
    return out


def smoothness(cmd_tcp: np.ndarray) -> float:
    """95th percentile over an episode of |second difference| of the commanded tool position (mm per step^2)."""
    p = np.asarray(cmd_tcp, dtype=float)[:, :3]
    if len(p) < 3:
        return 0.0
    d2 = np.linalg.norm(p[2:] - 2 * p[1:-1] + p[:-2], axis=1) * 1000.0
    return float(np.percentile(d2, 95))
