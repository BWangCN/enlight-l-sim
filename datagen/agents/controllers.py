"""Controllers of the Enlight L + Grav agent. Subclasses of ManiSkill 3.0.1 controllers (third-party code is
subclassed, never edited).

GravWidthController
    One action: the commanded pad gap in metres (0 .. 0.100), the bridge's gripper convention, converted with
    the EXACT pad-gap relation (datagen/agents/grav.py). It drives the two outer knuckles only; the Grav's
    parallelograms are closed by point constraints (EnlightLGrav._after_loading_articulation), so the pads
    stay parallel and the inner joints are passive. A gap target ramps towards the command at the gripper
    command speed (datagen/config.py grav_command_params, 0.05 m/s), once per simulation sub-step; the ramp state is part of the controller state (env.get_state_dict()), so a
    recorded episode replays exactly.
    The Grav has ONE motor: its mechanism keeps the two fingers symmetric, and its force mode holds an
    object with a set force. Here both knuckles get one common target, computed every sub-step from the
    MEASURED knuckle angles theta_L, theta_R:
            theta* = clamp(theta(ramp gap), mean(theta) - D, mean(theta) + D),
            D = grip_force * 0.058 m * cos(mean(theta)) / stiffness.
    In free motion the ramp stays inside the band and the knuckles track it (position control); when an
    object blocks the pads the target stays D beyond the contact, so each pad presses with grip_force (the
    gripper command force, datagen/config.py grav_command_params, 20 N) whatever the object width,
    and the drives never saturate. Because both knuckles share one target, a sideways shift of the fingers
    meets the stiffness of both drives: the fingers stay centred, as with the Grav's single motor.
    Alternatives that were tried in this simulation and do not work: two independent, saturated knuckle drives let a held cube drift 10 mm sideways
    during a lift; a PhysX gear joint between the knuckles works on the CPU backend but has no effect on the
    GPU backend; driving the inner joints as followers of the measured knuckle angles (no closed loop)
    gave 4 N instead of 20 N on the pads, because the serial chain loads the knuckle with the full height
    of the contact point instead of 0.058 m * cos(theta).
    Two details of ManiSkill 3.0.1 (read in mani_skill/envs/sapien_env.py) are handled here:
      - on the GPU backend, drive targets written in before_simulation_step() are not pushed to PhysX
        (BaseEnv._step_action applies targets once, after set_action), and joint states are fetched once
        per control step; the controller fetches them and pushes targets itself every sub-step, so the CPU
        and GPU backends run the same feedback;
      - BaseEnv.reset() resets the controllers after it has set scene._reset_mask back to all ones, so on a
        partial reset (PPO auto-reset) it resets every environment's controller, including the ramp of
        environments that are holding an object. EnlightLGrav.reset(), which runs while the mask is
        still partial, records it in scene._dg_reset_mask, and only those environments are reset here.

PDEEPoseQuatController
    Absolute tool pose in the robot base frame, [x, y, z, qw, qx, qy, qz] (the bridge's RobotInterface
    convention: metres, scalar-first quaternion, frame of the URDF base_link). Each control step solves a
    damped-least-squares IK for the tool link (grav_tcp) from the measured joint positions, a few
    iterations, clamped to the joint limits given in the config (the bridge's soft limits), on the
    simulation device (CPU and GPU use the same code, unlike ManiSkill's PDEEPoseController, which runs
    Pinocchio IK on the CPU and a single Levenberg-Marquardt step on the GPU).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence, Union

import numpy as np
import torch
from gymnasium import spaces

from mani_skill.agents.controllers.pd_joint_pos import PDJointPosController, PDJointPosControllerConfig

from datagen.agents import grav


# --------------------------------------------------------------------------------------------- gripper
class GravWidthController(PDJointPosController):
    config: "GravWidthControllerConfig"

    def _initialize_action_space(self):
        if self.config.normalize_action:
            self.single_action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        else:
            self.single_action_space = spaces.Box(
                np.float32([grav.WIDTH_MIN]), np.float32([grav.WIDTH_MAX]), dtype=np.float32
            )

    def _preprocess_action(self, action: torch.Tensor):
        # The base class maps [-1, 1] to the joint limits when normalize_action is set; here the action is
        # a width, so do the mapping explicitly and never clip in joint space.
        if action.ndim == 1:
            action = action[None]
        action = action.to(self.device)
        if self.config.normalize_action:
            action = grav.WIDTH_MIN + (torch.clamp(action, -1.0, 1.0) + 1.0) * 0.5 * (grav.WIDTH_MAX - grav.WIDTH_MIN)
        return torch.clamp(action, grav.WIDTH_MIN, grav.WIDTH_MAX)

    def _idx(self):
        if not hasattr(self, "_i"):
            names = [j.name for j in self.joints]
            assert sorted(names) == ["left_outer_knuckle_joint", "right_outer_knuckle_joint"], names
            self._i = {n: names.index(n) for n in names}
            k = np.broadcast_to(np.asarray(self.config.stiffness, dtype=float), len(names))
            assert k[0] == k[1], "both outer knuckles need the same stiffness"
            self._k_outer = float(k[0])
        return self._i

    def measured_thetas(self) -> tuple[torch.Tensor, torch.Tensor]:
        i = self._idx()
        q = self.qpos
        return q[:, i["left_outer_knuckle_joint"]], q[:, i["right_outer_knuckle_joint"]]

    def measured_gap_from_joints(self) -> torch.Tensor:
        th_l, th_r = self.measured_thetas()
        return grav.GAP_OFFSET + grav.BAR_LENGTH * (torch.sin(th_l) + torch.sin(th_r))

    def _targets(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Position and velocity targets of the two outer knuckles for the coming sub-step.
        The linkage is light, so within one 120 Hz sub-step a knuckle reaches its target and stops: in free
        motion the knuckles move by (theta* - theta) per sub-step, and the force-mode lead D must exceed one
        ramp step (EnlightLGrav chooses the stiffness accordingly), otherwise D and not the ramp sets the speed."""
        th_l, th_r = self.measured_thetas()
        dt = 1.0 / self._sim_freq
        th_m = 0.5 * (th_l + th_r)
        lead = self.config.grip_force * grav.BAR_LENGTH * torch.cos(th_m) / self._k_outer
        th_ramp = grav.theta_from_gap(self._gap_target)
        w_ramp = (th_ramp - grav.theta_from_gap(self._gap_target_prev)) / dt
        lo, hi = th_m - lead, th_m + lead
        tracking = (th_ramp >= lo) & (th_ramp <= hi)  # free motion along the ramp; otherwise force mode
        th_drive = torch.minimum(torch.maximum(th_ramp, lo), hi)
        w_drive = torch.where(tracking, w_ramp, torch.zeros_like(w_ramp))
        return th_drive[:, None].repeat(1, 2), w_drive[:, None].repeat(1, 2)

    def _write_targets(self, mask: torch.Tensor | None = None):
        """Write the linkage targets (of the environments in mask, default the scene's current reset mask) and,
        on the GPU backend, push them to PhysX immediately."""
        targets, vel = self._targets()
        mask = self.scene._reset_mask if mask is None else mask
        m = mask.to(targets.device)
        self._target_qpos = targets
        self.set_drive_targets(targets[m])
        self.articulation.set_joint_drive_velocity_targets(vel[m], self.joints, self.active_joint_indices)
        if self.scene.gpu_sim_enabled:
            self.scene.px.gpu_apply_articulation_target_position()
            self.scene.px.gpu_apply_articulation_target_velocity()

    def reset(self):
        super().reset()
        n = self.scene.num_envs
        rec = getattr(self.scene, "_dg_reset_mask", None)
        self.scene._dg_reset_mask = None  # consumed: a later reset outside BaseEnv.reset() resets all
        if not hasattr(self, "_gap_target"):
            self._gap_target = torch.zeros(n, device=self.device)
            self._gap_command = torch.zeros(n, device=self.device)
            mask = torch.ones(n, dtype=torch.bool, device=self.device)
        elif rec is None:
            mask = torch.ones(n, dtype=torch.bool, device=self.device)
        else:
            mask = rec.to(self.device)
        g = self.measured_gap_from_joints()
        self._gap_target[mask] = g[mask]
        self._gap_command[mask] = g[mask]
        self._gap_target_prev = self._gap_target.clone()
        self._write_targets()  # scene._reset_mask is all ones here: rewrite every environment's targets

    def set_action(self, action: torch.Tensor):
        action = self._preprocess_action(action)
        self._step = 0
        self._start_qpos = self.qpos
        self._gap_command = torch.broadcast_to(action[:, 0], self._gap_command.shape).clone()

    def before_simulation_step(self):
        self._step += 1
        if self.scene.gpu_sim_enabled:  # joint states are otherwise fetched once per control step
            self.scene.px.gpu_fetch_articulation_qpos()
            self.scene.px.gpu_fetch_articulation_qvel()
        max_step = self.config.max_speed / self._sim_freq if self.config.max_speed > 0 else float("inf")
        delta = torch.clamp(self._gap_command - self._gap_target, -max_step, max_step)
        self._gap_target_prev = self._gap_target
        self._gap_target = self._gap_target + delta
        self._write_targets()

    @property
    def _sim_freq(self) -> float:
        return float(self._control_freq * self._sim_steps)

    def get_state(self) -> dict:
        return {"gap_target": self._gap_target.clone(), "gap_command": self._gap_command.clone()}

    def set_state(self, state: dict):
        """Restore the ramp state. During a (partial) reset the given state covers only the environments in
        scene._reset_mask (BaseEnv.set_state_dict(states, env_idx)); otherwise all environments."""
        if not state:
            return
        mask = self.scene._reset_mask.to(self.device)
        self._gap_target[mask] = state["gap_target"].to(self.device, torch.float32).reshape(-1)
        self._gap_command[mask] = state["gap_command"].to(self.device, torch.float32).reshape(-1)
        self._gap_target_prev = self._gap_target.clone()
        self._write_targets(mask)


@dataclass
class GravWidthControllerConfig(PDJointPosControllerConfig):
    max_speed: float = grav.WIDTH_SPEED
    """Maximum speed of the pad-gap target, m/s (0 = no limit)."""
    grip_force: float = 20.0
    """Force of each pad on a held object, N (datagen/config.py grav_command_params)."""
    normalize_action: bool = False
    controller_cls = GravWidthController


# --------------------------------------------------------------------------------------- tool pose
def _quat_wxyz_to_matrix(q: torch.Tensor) -> torch.Tensor:
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(q.shape[:-1] + (3, 3))


def _rotation_error(R_target: torch.Tensor, R_cur: torch.Tensor) -> torch.Tensor:
    """Axis-angle vector (base frame) of R_target @ R_cur^T."""
    R = R_target @ R_cur.transpose(-1, -2)
    cos = torch.clamp((R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1) / 2, -1.0, 1.0)
    angle = torch.acos(cos)
    v = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], dim=-1)
    s = torch.sin(angle)
    small = s.abs() < 1e-6
    k = torch.where(small, 0.5 * torch.ones_like(angle), angle / (2 * torch.where(small, torch.ones_like(s), s)))
    out = v * k[..., None]
    # angle close to pi: fall back to the axis from the diagonal (rare for per-step errors)
    near_pi = angle > np.pi - 1e-3
    if near_pi.any():
        diag = torch.stack([R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]], dim=-1)
        axis = torch.sqrt(torch.clamp((diag + 1) / 2, min=0.0))
        out = torch.where(near_pi[..., None], axis * angle[..., None], out)
    return out


def _axis_angle_to_matrix(v: torch.Tensor) -> torch.Tensor:
    """Rodrigues: axis-angle vectors (N, 3) -> rotation matrices (N, 3, 3)."""
    theta = torch.linalg.norm(v, dim=-1, keepdim=True)
    k = v / torch.clamp(theta, min=1e-12)
    K = torch.zeros(v.shape[:-1] + (3, 3), device=v.device, dtype=v.dtype)
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    s, c = torch.sin(theta)[..., None], torch.cos(theta)[..., None]
    eye = torch.eye(3, device=v.device, dtype=v.dtype).expand_as(K)
    return eye + s * K + (1 - c) * (K @ K)


class ToolChain:
    """Batched forward kinematics and geometric Jacobian of the serial chain from the URDF's root link to the tool
    link (revolute and fixed joints, read from the URDF), in torch on a device: per revolute joint, the fixed
    origin transform followed by a rotation about the joint axis; fixed joints are folded into the next origin or
    the tail. Jacobian rows: linear velocity of the tool point, then angular velocity, both in the root frame.
    (Replaces pytorch_kinematics' serial chain, which took about 30 ms per forward-kinematics call for 1024
    environments; datagen/tests/test_controllers.py checks both against each other.)"""

    def __init__(self, urdf_path: str, end_link: str, device):
        import xml.etree.ElementTree as ET

        root = ET.parse(urdf_path).getroot()
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
        chain, link = [], end_link
        while link in by_child:
            j = by_child[link]
            chain.append(j)
            link = j.find("parent").get("link")
        chain.reverse()
        origins, axes, acc = [], [], np.eye(4)
        for j in chain:
            o = j.find("origin")
            xyz = np.array([float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
            rpy = np.array([float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()])
            T = np.eye(4)
            T[:3, :3] = _rpy_to_matrix_np(rpy)
            T[:3, 3] = xyz
            acc = acc @ T
            if j.get("type") in ("revolute", "continuous"):
                a = j.find("axis")
                axis = np.array([float(v) for v in (a.get("xyz") if a is not None else "1 0 0").split()])
                origins.append(acc)
                axes.append(axis / np.linalg.norm(axis))
                acc = np.eye(4)
            elif j.get("type") != "fixed":
                raise ValueError(f"unsupported joint type {j.get('type')} in the tool chain")
        self.device = device
        self.n = len(origins)
        self._origins = torch.tensor(np.stack(origins), dtype=torch.float32, device=device)  # (n, 4, 4)
        self._axes = torch.tensor(np.stack(axes), dtype=torch.float32, device=device)  # (n, 3)
        self._tail = torch.tensor(acc, dtype=torch.float32, device=device)  # (4, 4)

    def _frames(self, q: torch.Tensor):
        """Joint frames (after each origin, before the joint rotation) and the tool frame."""
        q = q.to(self.device, torch.float32)
        N = q.shape[0]
        T = torch.eye(4, device=self.device, dtype=torch.float32).expand(N, 4, 4)
        frames = []
        for i in range(self.n):
            T = T @ self._origins[i]
            frames.append(T)
            R = _axis_angle_to_matrix(self._axes[i].expand(N, 3) * q[:, i : i + 1])
            Rj = torch.eye(4, device=self.device, dtype=torch.float32).repeat(N, 1, 1)
            Rj[:, :3, :3] = R
            T = T @ Rj
        return frames, T @ self._tail

    def fk(self, q: torch.Tensor) -> torch.Tensor:
        return self._frames(q)[1]

    def fk_jacobian(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        frames, T = self._frames(q)
        p_e = T[:, :3, 3]
        cols = []
        for i, F in enumerate(frames):
            z = F[:, :3, :3] @ self._axes[i]
            cols.append(torch.cat([torch.cross(z, p_e - F[:, :3, 3], dim=-1), z], dim=-1))
        return T, torch.stack(cols, dim=-1)  # (N, 4, 4), (N, 6, n)

    def jacobian(self, q: torch.Tensor) -> torch.Tensor:
        return self.fk_jacobian(q)[1]


def _rpy_to_matrix_np(rpy: np.ndarray) -> np.ndarray:
    """URDF roll-pitch-yaw: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def dls_ik(
    tool: ToolChain,
    q0: torch.Tensor,
    target_pos: torch.Tensor,
    target_R: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    iterations: int = 4,
    damping: float = 1e-3,
    max_step: float = 0.5,
) -> torch.Tensor:
    """Batched damped-least-squares IK in the base frame, clamped to [lower, upper]."""
    q = q0.clone()
    eye = torch.eye(6, device=q.device, dtype=q.dtype)[None]
    for _ in range(iterations):
        T, J = tool.fk_jacobian(q)
        e = torch.cat([target_pos - T[:, :3, 3], _rotation_error(target_R, T[:, :3, :3])], dim=-1)
        JJt = J @ J.transpose(1, 2) + (damping**2) * eye
        dq = (J.transpose(1, 2) @ torch.linalg.solve(JJt, e[..., None]))[..., 0]
        scale = torch.clamp(dq.abs().max(dim=1, keepdim=True).values / max_step, min=1.0)
        q = torch.clamp(q + dq / scale, lower, upper)
    return q


class PDEEPoseQuatController(PDJointPosController):
    config: "PDEEPoseQuatControllerConfig"

    def _initialize_joints(self):
        super()._initialize_joints()
        self.tool = ToolChain(self.config.urdf_path, self.config.ee_link, self.device)
        lim = np.asarray(self.config.ik_limits, dtype=np.float32)
        self._ik_lower = torch.tensor(lim[:, 0], device=self.device)
        self._ik_upper = torch.tensor(lim[:, 1], device=self.device)

    def _initialize_action_space(self):
        low = np.float32([-2, -2, -2, -1, -1, -1, -1])
        high = np.float32([2, 2, 2, 1, 1, 1, 1])
        self.single_action_space = spaces.Box(low, high, dtype=np.float32)

    def _preprocess_action(self, action: torch.Tensor):
        if action.ndim == 1:
            action = action[None]
        return action.to(self.device, dtype=torch.float32)

    def tool_pose_in_base(self) -> torch.Tensor:
        """Measured tool pose (N, 4, 4) in the base frame, from the measured joint positions."""
        return self.tool.fk(self.qpos)

    def set_action(self, action: torch.Tensor):
        action = self._preprocess_action(action)
        self._step = 0
        self._start_qpos = self.qpos
        target_R = _quat_wxyz_to_matrix(action[:, 3:7])
        q = dls_ik(
            self.tool,
            self.qpos,
            action[:, :3],
            target_R,
            self._ik_lower,
            self._ik_upper,
            iterations=self.config.ik_iterations,
            damping=self.config.ik_damping,
        )
        self._target_qpos = q
        self.set_drive_targets(self._target_qpos)

    def get_state(self) -> dict:
        return {}


@dataclass
class PDEEPoseQuatControllerConfig(PDJointPosControllerConfig):
    ee_link: str = "grav_tcp"
    urdf_path: str = ""
    ik_limits: Union[Sequence[Sequence[float]], np.ndarray] = field(default_factory=list)
    """(7, 2) joint limits for the IK (the bridge's soft limits)."""
    ik_iterations: int = 4
    ik_damping: float = 1e-3
    normalize_action: bool = False
    controller_cls = PDEEPoseQuatController


class PDEEDeltaPoseEnvelopeController(PDEEPoseQuatController):
    """Control mode for the reinforcement-learning generator, pd_ee_delta_pose_envelope.

    The action (6 values in [-1, 1]) changes the tool pose RELATIVE TO THE MEASURED tool pose, in the Enlight base
    frame, as the bridge's SafetyEnvelope judges a command (bridge/core/safety.py: relative to the measured pose,
    at most min(max_translation_per_cmd, max_linear_vel dt) and min(max_rotation_per_cmd, max_angular_vel dt),
    target inside the workspace box): translation = a[:3] * pos_bound, its norm clipped to pos_norm_max;
    rotation = the axis-angle vector a[3:] * rot_bound (applied on the left, base axes), its norm clipped to
    rot_norm_max; the target position is clipped into the workspace box. Damped-least-squares IK from the
    measured joint positions gives the joint target. With pos_norm_max and rot_norm_max below the envelope's
    per-command limits, no command of this mode is clipped by the bridge (up to the IK error, checked on the
    recorded data)."""

    config: "PDEEDeltaPoseEnvelopeControllerConfig"

    def _initialize_joints(self):
        super()._initialize_joints()
        self._ws_lo = torch.tensor(np.asarray(self.config.workspace_min, np.float32), device=self.device)
        self._ws_hi = torch.tensor(np.asarray(self.config.workspace_max, np.float32), device=self.device)

    def _initialize_action_space(self):
        self.single_action_space = spaces.Box(-np.ones(6, np.float32), np.ones(6, np.float32), dtype=np.float32)

    def set_action(self, action: torch.Tensor):
        a = torch.clamp(self._preprocess_action(action), -1.0, 1.0)
        cfg = self.config
        dp = a[:, :3] * cfg.pos_bound
        dp = dp * torch.clamp(cfg.pos_norm_max / torch.clamp(torch.linalg.norm(dp, dim=1, keepdim=True), min=1e-12), max=1.0)
        dr = a[:, 3:6] * cfg.rot_bound
        dr = dr * torch.clamp(cfg.rot_norm_max / torch.clamp(torch.linalg.norm(dr, dim=1, keepdim=True), min=1e-12), max=1.0)
        self._step = 0
        self._start_qpos = self.qpos
        T = self.tool.fk(self.qpos)
        target_p = torch.minimum(torch.maximum(T[:, :3, 3] + dp, self._ws_lo), self._ws_hi)
        target_R = _axis_angle_to_matrix(dr) @ T[:, :3, :3]
        q0 = self.qpos
        q = dls_ik(self.tool, q0, target_p, target_R, self._ik_lower, self._ik_upper,
                   iterations=cfg.ik_iterations, damping=cfg.ik_damping)
        # With a joint at its limit the IK moves the other joints far to compensate, and the commanded tool pose
        # (forward kinematics of the joint target) can leave the bounds: pull the target back towards the
        # measured joints until the commanded pose is within the step bounds and the workspace box.
        for _ in range(4):
            Tc = self.tool.fk(q)
            d = Tc[:, :3, 3] - T[:, :3, 3]
            n_p = torch.linalg.norm(d, dim=1)
            n_r = torch.linalg.norm(_rotation_error(Tc[:, :3, :3], T[:, :3, :3]), dim=1)
            s = torch.minimum(cfg.pos_norm_max / torch.clamp(n_p, min=1e-9), cfg.rot_norm_max / torch.clamp(n_r, min=1e-9))
            # fraction of the way from the measured position to the commanded one that stays inside the box
            hi_room = torch.where(d > 1e-9, (self._ws_hi - T[:, :3, 3]) / torch.clamp(d, min=1e-9), torch.full_like(d, 2.0))
            lo_room = torch.where(d < -1e-9, (self._ws_lo - T[:, :3, 3]) / torch.clamp(d, max=-1e-9), torch.full_like(d, 2.0))
            s = torch.minimum(s, torch.clamp(torch.minimum(hi_room, lo_room).min(dim=1).values, min=0.0))
            s = torch.clamp(0.98 * s, max=1.0)
            if bool((s >= 0.98).all()):
                break
            q = torch.where((s < 0.98)[:, None], q0 + s[:, None] * (q - q0), q)
        self._target_qpos = q
        self.set_drive_targets(self._target_qpos)


@dataclass
class PDEEDeltaPoseEnvelopeControllerConfig(PDEEPoseQuatControllerConfig):
    pos_bound: float = 0.010  # m per axis at |a| = 1
    pos_norm_max: float = 0.015  # m; the cell's envelope allows 0.0167 m per 15 Hz command
    rot_bound: float = 0.05  # rad per axis at |a| = 1
    rot_norm_max: float = 0.06  # rad; the cell's envelope allows 0.0667 rad per 15 Hz command
    workspace_min: Sequence[float] = (0.20, -0.45, -0.13)
    workspace_max: Sequence[float] = (0.75, 0.45, 0.70)
    controller_cls = PDEEDeltaPoseEnvelopeController
