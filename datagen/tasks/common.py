"""Shared pieces of the simulated tasks: the Enlight cell (table, pedestal, robot placement), the control rate,
the two cameras, and observations in the bridge's conventions.

Pedestal cell: ManiSkill's TableSceneBuilder table (top at world z = 0). The Enlight base stands on a
pedestal at world (-0.465, 0, 0.15): 0.15 m closer to the work area than ManiSkill's Panda (x = -0.615) and
0.15 m above the table top (T_F_E = (0.15, 0, 0.15)). Base frame axes = world axes.
"""

from __future__ import annotations

import numpy as np
import sapien
import torch
import yaml

from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import common, sapien_utils
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import GPUMemoryConfig, SceneConfig, SimConfig

from datagen import config as C
from datagen.agents.enlight import EnlightLGrav, HOME_Q, gripper_qpos
from datagen.agents import grav

REPO = C.REPO
ROBOT_INIT_QPOS_NOISE = 0.02  # rad, uniform, arm joints


def camera_config() -> dict:
    return yaml.safe_load((REPO / "datagen/configs/cameras.yaml").read_text())


class EnlightTableSceneBuilder(TableSceneBuilder):
    """ManiSkill's table scene plus a pedestal under the Enlight base; places and initialises the robot."""

    def __init__(self, env, robot_init_qpos_noise=ROBOT_INIT_QPOS_NOISE, init_gripper_gap=grav.WIDTH_MAX, home_q=HOME_Q):
        super().__init__(env, robot_init_qpos_noise=robot_init_qpos_noise)
        self.init_gripper_gap = init_gripper_gap
        self.home_q = np.asarray(home_q, dtype=float)

    def build(self):
        super().build()
        hs = C.params()["pedestal_half_size"]
        base = C.enlight_base_world()
        b = self.scene.create_actor_builder()
        b.add_box_collision(half_size=hs)
        b.add_box_visual(half_size=hs, material=sapien.render.RenderMaterial(base_color=[0.35, 0.35, 0.38, 1]))
        b.initial_pose = sapien.Pose(p=[base[0], base[1], base[2] - hs[2]])
        self.pedestal = b.build_kinematic(name="enlight_pedestal")
        self.scene_objects.append(self.pedestal)

    def initialize(self, env_idx: torch.Tensor):
        super().initialize(env_idx)  # sets the table pose; does nothing for unknown robots
        b = len(env_idx)
        q_arm = torch.as_tensor(self.home_q, dtype=torch.float32)[None].repeat(b, 1)
        noise = (torch.rand((b, 7)) * 2 - 1) * self.robot_init_qpos_noise
        qg = torch.as_tensor(gripper_qpos(self.init_gripper_gap), dtype=torch.float32)[None].repeat(b, 1)
        qpos = torch.cat([q_arm + noise, qg], dim=1)
        self.env.agent.reset(qpos)
        self.env.agent.robot.set_pose(sapien.Pose(p=C.enlight_base_world().tolist()))


class EnlightTaskBase(BaseEnv):
    """Base class: Enlight cell, CONTROL_HZ, exterior + wrist cameras, bridge-convention observations."""

    SUPPORTED_ROBOTS = ["enlight_l_grav"]
    agent: EnlightLGrav
    exterior_jitter = True

    def __init__(self, *args, robot_uids="enlight_l_grav", robot_init_qpos_noise=ROBOT_INIT_QPOS_NOISE, **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sim_config(self):
        return SimConfig(
            sim_freq=C.sim_freq(),
            control_freq=C.control_hz(),
            scene_config=SceneConfig(solver_position_iterations=C.solver_position_iterations()),
            gpu_memory_config=GPUMemoryConfig(found_lost_pairs_capacity=2**25, max_rigid_patch_count=2**19, max_rigid_contact_count=2**21),
        )

    # ------------------------------------------------------------------ scene
    def _load_agent(self, options: dict):
        # BaseEnv's explicitly: a task that also derives from an upstream task (EnlightPickCubeEnv) reaches
        # that task's _load_agent through super(), which places the Panda, unless this calls BaseEnv's
        BaseEnv._load_agent(self, options, sapien.Pose(p=C.enlight_base_world().tolist()))

    def _build_cell(self):
        self.table_scene = EnlightTableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise,
                                                    home_q=getattr(self, "init_arm_qpos", HOME_Q))
        self.table_scene.build()
        self.exterior_mount = self.scene.create_actor_builder().build_kinematic(name="exterior_camera_mount")

    @property
    def _default_sensor_configs(self):
        c = camera_config()
        w, h = C.image_size()
        e = c["exterior"]
        return [
            CameraConfig(
                uid="exterior",
                pose=sapien.Pose(),
                width=w,
                height=h,
                fov=np.deg2rad(e["fovy_deg"]),
                near=e["near"],
                far=e["far"],
                mount=self.exterior_mount,
            )
        ]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at(eye=[0.55, -0.55, 0.55], target=[-0.15, 0.0, 0.05])
        return CameraConfig("render_camera", pose, 512, 512, np.deg2rad(50), 0.01, 100)

    # ------------------------------------------------------------------ success held for N steps; exact replay
    SUCCESS_HOLD_STEPS = 5  # the success conditions must hold for 5 consecutive steps

    def _streak(self):
        if getattr(self, "_success_streak", None) is None or self._success_streak.shape[0] != self.num_envs:
            self._success_streak = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
            self._streak_at = torch.full((self.num_envs,), -1, dtype=torch.int32, device=self.device)
        return self._success_streak

    def _update_streak(self, now: torch.Tensor) -> torch.Tensor:
        """Count the consecutive steps on which `now` holds; returns streak >= SUCCESS_HOLD_STEPS. Updated at most
        once per elapsed step (evaluate() can be called more than once per step)."""
        self._streak()
        steps = self.elapsed_steps.to(device=self.device, dtype=torch.int32)
        upd = steps != self._streak_at
        nxt = torch.where(now.to(self.device), self._success_streak + 1, torch.zeros_like(self._success_streak))
        self._success_streak = torch.where(upd, nxt, self._success_streak)
        self._streak_at = torch.where(upd, steps, self._streak_at)
        return self._success_streak >= self.SUCCESS_HOLD_STEPS

    def _ensure_prev_action(self) -> None:
        """Previous action for the reward's action-change penalty: (N, action dim), fixed shape so that it can
        be recorded with the state (RecordEpisode stacks the state of every step)."""
        dim = int(np.prod(self.agent.single_action_space.shape))
        if getattr(self, "_prev_action", None) is None or tuple(self._prev_action.shape) != (self.num_envs, dim):
            self._prev_action = torch.zeros(self.num_envs, dim, device=self.device)
            self._prev_action_step = torch.full((self.num_envs,), -10, dtype=torch.int32, device=self.device)

    def get_state_dict(self):
        """Simulator state + controller state (ManiSkill) + the task state a replay needs: the success streak,
        the elapsed steps (the streak and the penalty are keyed by them) and the previous action (reward)."""
        s = super().get_state_dict()
        self._ensure_prev_action()
        s["task"] = {
            "success_streak": self._streak().clone().float()[:, None],
            "elapsed_steps": self.elapsed_steps.to(self.device).clone().float()[:, None],
            "prev_action": self._prev_action.clone(),
            "prev_action_step": self._prev_action_step.clone().float()[:, None],
        }
        return s

    def set_state_dict(self, state: dict, env_idx: torch.Tensor | None = None):
        """ManiSkill 3.0.1's BaseEnv.set_state_dict restores actors and articulations only, although
        get_state_dict() also returns the controller state: restore the controller state (the Grav ramp) and
        the task state too, so that a recorded episode replays exactly (observations, rewards, success)."""
        state = dict(state)
        ctrl = state.pop("controller", None)
        task = state.pop("task", None)
        if ctrl is not None:  # replay passes numpy arrays read from the h5 file
            ctrl = common.to_tensor(ctrl, device=self.device)
        super().set_state_dict(state, env_idx)
        prev = self.scene._reset_mask.clone()
        mask = torch.zeros(self.num_envs, dtype=torch.bool, device=prev.device)
        if env_idx is None:
            mask[:] = True
        else:
            mask[torch.as_tensor(env_idx, device=prev.device)] = True
        self.scene._reset_mask = mask
        try:
            if ctrl is not None:
                self.agent.set_controller_state(ctrl)
        finally:
            self.scene._reset_mask = prev
        self._streak()
        self._ensure_prev_action()
        m = mask.to(self.device)

        def col(x, dtype):
            return torch.as_tensor(x, device=self.device).reshape(self.num_envs, -1)[:, 0].round().to(dtype)

        if task is not None:
            self._success_streak[m] = col(task["success_streak"], torch.int32)[m]
            if "elapsed_steps" in task:
                self._elapsed_steps[m] = col(task["elapsed_steps"], self._elapsed_steps.dtype)[m].to(self._elapsed_steps.device)
            if "prev_action" in task and tuple(torch.as_tensor(task["prev_action"]).shape) == tuple(self._prev_action.shape):
                self._prev_action[m] = torch.as_tensor(task["prev_action"], device=self.device, dtype=torch.float32)[m]
                self._prev_action_step[m] = col(task["prev_action_step"], torch.int32)[m]
        self._streak_at[m] = self.elapsed_steps.to(device=self.device, dtype=torch.int32)[m]

    def _action_change(self, action) -> torch.Tensor:
        """|a_t - a_(t-1)| per environment for the reward's action-change penalty; 0 on the first
        step of an episode. BaseEnv.step computes the reward once per step, after incrementing elapsed_steps."""
        a = action if isinstance(action, torch.Tensor) else torch.as_tensor(action, device=self.device)
        a = a.reshape(self.num_envs, -1).to(self.device, torch.float32)
        steps = self.elapsed_steps.to(device=self.device, dtype=torch.int32)
        self._ensure_prev_action()
        if self._prev_action.shape != a.shape:  # an action of another size (should not happen)
            self._prev_action = torch.zeros_like(a)
            self._prev_action_step = torch.full((self.num_envs,), -10, dtype=torch.int32, device=self.device)
        valid = self._prev_action_step == steps - 1
        d = torch.where(valid, torch.linalg.norm(a - self._prev_action, dim=1), torch.zeros(self.num_envs, device=self.device))
        self._prev_action = a.clone()
        self._prev_action_step = steps.clone()
        return d

    def _initialize_cell(self, env_idx: torch.Tensor):
        self._ensure_prev_action()
        self._prev_action_step[env_idx.to(self.device)] = -10
        # zeroed too, so that the state after a reset depends only on the seed (the step -10 marks it invalid; the
        # reward never uses it)
        self._prev_action[env_idx.to(self.device)] = 0.0
        self._streak()
        self._success_streak[env_idx.to(self.device)] = 0
        self._streak_at[env_idx.to(self.device)] = -1
        self.table_scene.initialize(env_idx)
        b = len(env_idx)
        e = camera_config()["exterior"]
        base = sapien_utils.look_at(eye=e["eye"], target=e["look_at"])
        p = torch.as_tensor(base.p, dtype=torch.float32).reshape(-1, 3)[:1].repeat(b, 1)
        q = torch.as_tensor(base.q, dtype=torch.float32).reshape(-1, 4)[:1].repeat(b, 1)
        if self.exterior_jitter:
            jp, jr = e["jitter"]["position_m"], np.deg2rad(e["jitter"]["rotation_deg"])
            # uniform in a ball of radius jp
            d = torch.randn((b, 3))
            d = d / torch.linalg.norm(d, dim=1, keepdim=True) * (torch.rand((b, 1)) ** (1 / 3)) * jp
            p = p + d
            axis = torch.randn((b, 3))
            axis = axis / torch.linalg.norm(axis, dim=1, keepdim=True)
            ang = torch.rand((b, 1)) * jr
            dq = torch.cat([torch.cos(ang / 2), axis * torch.sin(ang / 2)], dim=1)
            q = quat_mul(dq, q)
        self.exterior_mount.set_pose(Pose.create_from_pq(p, q))

    # ------------------------------------------------------------------ bridge-convention robot state
    def _draw_instructions(self, env_idx: torch.Tensor, n_templates: int) -> None:
        """Instruction template per reset environment, from ManiSkill's per-environment episode RNG (seeded by
        that environment's own seed; torch draws in _initialize_episode are seeded by the first environment's seed
        only, ManiSkill 3.0.1 BaseEnv.reset), on the CPU."""
        idx = common.to_numpy(env_idx).astype(np.int64)
        draws = np.asarray(self._batched_episode_rng[idx].randint(0, n_templates)).reshape(-1)
        self.instruction_idx[torch.as_tensor(idx, device="cpu")] = torch.as_tensor(draws, dtype=torch.long, device="cpu")

    def to_base(self, p_world: torch.Tensor) -> torch.Tensor:
        """World-frame positions (..., 3) to the Enlight base frame (the base has the world's orientation)."""
        return p_world - torch.as_tensor(C.enlight_base_world(), dtype=p_world.dtype, device=p_world.device)

    def robot_state_bridge(self) -> dict:
        """Observation in the bridge's conventions: tool pose in the base frame [x,y,z,qw,qx,qy,qz], pad gap (m),
        7 joint positions (rad), 7 joint velocities (rad/s)."""
        return dict(
            tcp_pose=self.agent.tcp_pose7_base(),
            gripper_width=self.agent.gripper_width[:, None],
            q=self.agent.arm_qpos,
            qd=self.agent.arm_qvel,
        )

    def camera_params_base(self) -> dict:
        """Intrinsics (3x3) and camera-to-base extrinsics (4x4, OpenCV camera axes) of every sensor camera."""
        out = {}
        T_wb = self.agent.base_link.pose.to_transformation_matrix()  # (N,4,4) base in world
        T_bw = torch.linalg.inv(T_wb)
        for uid, sensor in self.scene.sensors.items():
            prm = sensor.get_params()
            ext = prm["extrinsic_cv"]  # (N,3,4) world -> camera (OpenCV)
            T_cw = torch.eye(4, device=ext.device).repeat(ext.shape[0], 1, 1)
            T_cw[:, :3, :] = ext
            T_wc = torch.linalg.inv(T_cw)
            out[uid] = dict(intrinsic_cv=prm["intrinsic_cv"], cam2world_cv=T_wc, cam2base_cv=T_bw.to(T_wc.device) @ T_wc)
        return out


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )
