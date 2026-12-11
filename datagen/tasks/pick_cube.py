"""EnlightPickCube-v1: ManiSkill's PickCube-v1 with the Enlight L + Grav, as a subclass of the
installed mani_skill/envs/tasks/tabletop/pick_cube.py (ManiSkill 3.0.1, 62ff3a5).

What changes against PickCube-v1 with the Panda, and why:
  - robot and cell: the Enlight on its pedestal at world (-0.465, 0, 0.15) (datagen/tasks/common.py), i.e.
    0.15 m closer to the work area and 0.15 m higher than the Panda (T_F_E);
  - work area adjusted to the reach: the cube and the goal x, y are uniform in a 20 cm square
    (upstream's size) centred 0.40 m in front of the Enlight base (world x = -0.065), and the goal is up to
    0.18 m above the cube (upstream: 0.30 m). Upstream's region kept in the world frame (0.365-0.565 m in
    front of the base, goals up to 0.30 m above the table) is beyond the Enlight's tool-down reach at its far
    edge and top: with it the motion planner solves 93 of 100 episodes, and the failures stretch the arm
    (elbow at 0.01 rad) and stop short. In the region used here, every pre-grasp, grasp and goal pose has a
    collision-free IK solution inside the bridge's soft joint limits (tool-down reach with a 3 cm margin) and
    lies inside the cell's SafetyEnvelope (bridge/configs/safety_cell.yaml);
  - control rate: CONTROL_HZ (15 Hz, sim 120 Hz) instead of 20 Hz (sim 100 Hz);
  - episode limit: 100 steps (6.7 s) instead of 50 (2.5 s at 20 Hz). The Grav closes at 0.05 m/s (the
    gripper command speed, datagen/config.py grav_command_params): closing from 100 mm on a 40 mm cube alone
    takes 1.2 s (18 steps);
  - "robot static" (success) and the static term of the dense reward use the 7 arm joints only (upstream
    strips the gripper joints only for the robots it knows; the Grav's six linkage joints move while the
    fingers close).
Everything else (cube 4 cm, goal threshold 0.025 m, success = cube within the threshold and robot static,
observations, dense reward) is upstream's.
"""

from __future__ import annotations

from typing import Any

import sapien
import torch

import mani_skill.envs.utils.randomization as randomization
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.envs.tasks.tabletop.pick_cube import PickCubeEnv
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose

from datagen.tasks.common import ROBOT_INIT_QPOS_NOISE, EnlightTaskBase

ENLIGHT_PICK_CUBE_CFG = dict(
    cube_half_size=0.02,
    goal_thresh=0.025,
    cube_spawn_half_size=0.1,
    cube_spawn_center=(-0.065, 0.0),  # world frame; = 0.40 m in front of the base (base at world x = -0.465)
    max_goal_height=0.18,
)
MAX_EPISODE_STEPS = 100


@register_env("EnlightPickCube-v1", max_episode_steps=MAX_EPISODE_STEPS)
class EnlightPickCubeEnv(EnlightTaskBase, PickCubeEnv):
    SUPPORTED_ROBOTS = ["enlight_l_grav"]

    def __init__(self, *args, robot_uids="enlight_l_grav", robot_init_qpos_noise=ROBOT_INIT_QPOS_NOISE, **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        for k, v in ENLIGHT_PICK_CUBE_CFG.items():
            setattr(self, k, v)
        # PickCubeEnv.__init__ loads the Panda's configuration (PICK_CUBE_CONFIGS) over the values above: skip it
        BaseEnv.__init__(self, *args, robot_uids=robot_uids, **kwargs)

    def _load_scene(self, options: dict):
        self._build_cell()
        self.cube = actors.build_cube(
            self.scene,
            half_size=self.cube_half_size,
            color=[1, 0, 0, 1],
            name="cube",
            initial_pose=sapien.Pose(p=[0, 0, self.cube_half_size]),
        )
        self.goal_site = actors.build_sphere(
            self.scene,
            radius=self.goal_thresh,
            color=[0, 1, 0, 1],
            name="goal_site",
            body_type="kinematic",
            add_collision=False,
            initial_pose=sapien.Pose(),
        )
        self._hidden_objects.append(self.goal_site)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        # upstream PickCubeEnv._initialize_episode with the Enlight cell instead of TableSceneBuilder
        with torch.device(self.device):
            b = len(env_idx)
            self._initialize_cell(env_idx)
            xyz = torch.zeros((b, 3))
            xyz[:, :2] = torch.rand((b, 2)) * self.cube_spawn_half_size * 2 - self.cube_spawn_half_size
            xyz[:, 0] += self.cube_spawn_center[0]
            xyz[:, 1] += self.cube_spawn_center[1]
            xyz[:, 2] = self.cube_half_size
            qs = randomization.random_quaternions(b, lock_x=True, lock_y=True)
            self.cube.set_pose(Pose.create_from_pq(xyz, qs))

            goal_xyz = torch.zeros((b, 3))
            goal_xyz[:, :2] = torch.rand((b, 2)) * self.cube_spawn_half_size * 2 - self.cube_spawn_half_size
            goal_xyz[:, 0] += self.cube_spawn_center[0]
            goal_xyz[:, 1] += self.cube_spawn_center[1]
            goal_xyz[:, 2] = torch.rand((b)) * self.max_goal_height + xyz[:, 2]
            self.goal_site.set_pose(Pose.create_from_pq(goal_xyz))

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        # upstream PickCubeEnv.compute_dense_reward; static term on the 7 arm joints
        tcp_to_obj_dist = torch.linalg.norm(self.cube.pose.p - self.agent.tcp_pose.p, axis=1)
        reward = 1 - torch.tanh(5 * tcp_to_obj_dist)
        is_grasped = info["is_grasped"]
        reward += is_grasped
        obj_to_goal_dist = torch.linalg.norm(self.goal_site.pose.p - self.cube.pose.p, axis=1)
        reward += (1 - torch.tanh(5 * obj_to_goal_dist)) * is_grasped
        static_reward = 1 - torch.tanh(5 * torch.linalg.norm(self.agent.arm_qvel, axis=1))
        reward += static_reward * info["is_obj_placed"]
        reward[info["success"]] = 5
        return reward
