"""EnlightGraspTest-v1: the Enlight cell with one object on the table, used by the robot-model checks (c)
and (d) (datagen/scripts/check_robot.py). Not a training task: no reward, success = grasped.

Objects: "cube" (4 cm, density 1000 kg/m^3 -> 64 g) or "cylinder" (66 mm diameter, 115 mm tall, upright,
density 1000 kg/m^3 -> 393 g, about a full drinks can). Position uniform in a 16 x 16 cm square centred
under the home tool position (base frame x = 0.40 m); cube yaw uniform.
The env can record the tool pose after every physics sub-step (record_substeps=True) for step responses.

Start pose: with an object, the arm starts from RAISED_Q (tool pointing down 0.30 m above the table at base
(0.40, 0)), not from HOME_Q (tool 0.09 m above the table): the 115 mm cylinder spawned under the home pose
stands between the open fingers at reset and is pushed over before the grasp (in 15 of 100 CPU trials).
RAISED_Q = READY_Q of datagen/agents/enlight.py.
"""

from __future__ import annotations

import numpy as np
import sapien
import torch

from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
import mani_skill.envs.utils.randomization as randomization

from datagen import config as C
from datagen.agents.enlight import READY_Q, READY_TCP_BASE
from datagen.tasks.common import EnlightTaskBase

RAISED_Q = READY_Q.tolist()  # datagen/agents/enlight.py
RAISED_TCP_BASE = READY_TCP_BASE.tolist()  # tool position of RAISED_Q in the base frame (m)
CUBE_HALF = 0.02
CYL_RADIUS, CYL_HALF_LENGTH = 0.033, 0.0575
SPAWN_CENTER_BASE_X = 0.40
SPAWN_HALF = 0.08


@register_env("EnlightGraspTest-v1", max_episode_steps=400)
class EnlightGraspTestEnv(EnlightTaskBase):
    def __init__(self, *args, object_kind="cube", record_substeps=False, raised_start=None, **kwargs):
        assert object_kind in ("cube", "cylinder", "none")
        self.object_kind = object_kind
        if raised_start is None:
            raised_start = object_kind != "none"
        if raised_start:
            self.init_arm_qpos = RAISED_Q
        self.record_substeps = record_substeps
        self.substep_log: list[torch.Tensor] = []
        super().__init__(*args, **kwargs)

    def _load_scene(self, options: dict):
        self._build_cell()
        if self.object_kind == "cube":
            self.obj = actors.build_cube(self.scene, half_size=CUBE_HALF, color=[0.8, 0.1, 0.1, 1], name="cube",
                                         initial_pose=sapien.Pose(p=[0, 0, CUBE_HALF]))
            self.obj_half_height = CUBE_HALF
        elif self.object_kind == "cylinder":
            b = self.scene.create_actor_builder()
            # SAPIEN capsules/cylinders are along x; rotate so the axis is vertical
            rot = sapien.Pose(q=[np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0])
            b.add_cylinder_collision(pose=rot, radius=CYL_RADIUS, half_length=CYL_HALF_LENGTH)
            b.add_cylinder_visual(pose=rot, radius=CYL_RADIUS, half_length=CYL_HALF_LENGTH,
                                  material=sapien.render.RenderMaterial(base_color=[0.1, 0.3, 0.8, 1]))
            b.initial_pose = sapien.Pose(p=[0, 0, CYL_HALF_LENGTH])
            self.obj = b.build(name="cylinder")
            self.obj_half_height = CYL_HALF_LENGTH
        else:
            self.obj = None
            self.obj_half_height = 0.0

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self._initialize_cell(env_idx)
            if self.obj is not None:
                base = C.enlight_base_world()
                xyz = torch.zeros((b, 3))
                xyz[:, 0] = base[0] + SPAWN_CENTER_BASE_X + (torch.rand(b) * 2 - 1) * SPAWN_HALF
                xyz[:, 1] = base[1] + (torch.rand(b) * 2 - 1) * SPAWN_HALF
                xyz[:, 2] = self.obj_half_height
                if self.object_kind == "cube":
                    q = randomization.random_quaternions(b, lock_x=True, lock_y=True)
                else:
                    q = torch.tensor([1.0, 0, 0, 0]).repeat(b, 1)
                self.obj.set_pose(Pose.create_from_pq(xyz, q))
        self.substep_log = []

    def _after_simulation_step(self):
        if self.record_substeps:
            if self.gpu_sim_enabled:  # GPU link poses are otherwise fetched once per control step only
                self.scene.px.gpu_fetch_articulation_link_pose()
            self.substep_log.append(self.agent.tcp_pose7_base().clone())

    def evaluate(self):
        if self.obj is None:
            return {"success": torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)}
        g = self.agent.is_grasping(self.obj)
        return {"success": g, "is_grasped": g}

    def _get_obs_extra(self, info: dict):
        obs = self.robot_state_bridge()
        if self.obj is not None and "state" in self.obs_mode:
            obs["obj_pose"] = self.obj.pose.raw_pose
        return obs

    def compute_dense_reward(self, obs, action, info):
        return torch.zeros(self.num_envs, device=self.device)

    def compute_normalized_dense_reward(self, obs, action, info):
        return self.compute_dense_reward(obs, action, info)
