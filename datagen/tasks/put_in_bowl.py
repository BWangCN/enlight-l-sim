"""EnlightPutInBowl-v1: put one object lying on the table into a bowl.

Scene: the Enlight cell (datagen/tasks/common.py), a YCB bowl (024_bowl, 162 mm wide, 55 mm deep) and one
object. Levels (option `level`):
  L0  a 4 cm cube;
  L1  three simple YCB objects (primitive shapes): 077_rubiks_cube, 061_foam_brick, 005_tomato_soup_can;
  L2  ten YCB objects whose smallest horizontal extent is at most 70 mm (and that fit in the bowl): the L1
      objects and 010_potted_meat_can, 007_tuna_fish_can, 014_lemon, 012_strawberry, 038_padlock,
      065-c_cups, 073-d_lego_duplo.
Each parallel environment holds one object (as in ManiSkill's PickSingleYCB-v1): identities are drawn from
the level's list with the per-environment episode RNG when the scene is (re)configured.

Randomisation per episode: object position and yaw, bowl position (base frame x 0.32-0.50 m, y -0.16..0.16
m, at least BOWL_R + object radius + 2 cm apart), robot initial joints (READY_Q: tool 0.30 m above the
table; +-0.02 rad, common.py), exterior
camera jitter (common.py), the instruction template.

Success (all held for SUCCESS_HOLD_STEPS = 5 consecutive steps, common.py): the object rests inside the
bowl (centre within BOWL_IN_R of the bowl axis horizontally, below the rim + its half height, touching the
bowl and not the table, slow), the gripper is open (pad gap at least the object's smallest horizontal
extent + 10 mm, capped at 95 mm) and clear of it (no contact between the gripper and the object; the tool
at least 3 cm above the object's highest point), and the robot is static (arm joint speeds <= 0.2 rad/s,
ManiSkill's is_static threshold). Episode limit 200 steps.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import sapien
import torch

from mani_skill.utils import common
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.actor import Actor
from mani_skill.utils.structs.pose import Pose

from datagen import config as C
from datagen.agents.enlight import READY_Q
from datagen.tasks.common import EnlightTaskBase

LEVELS = {
    "L0": ["cube"],
    "L1": ["077_rubiks_cube", "061_foam_brick", "005_tomato_soup_can"],
    "L2": ["077_rubiks_cube", "061_foam_brick", "005_tomato_soup_can", "010_potted_meat_can", "007_tuna_fish_can",
           "014_lemon", "012_strawberry", "038_padlock", "065-c_cups", "073-d_lego_duplo"],
}
OBJECT_NAMES = {
    "cube": "red cube", "077_rubiks_cube": "rubik's cube", "061_foam_brick": "foam brick",
    "005_tomato_soup_can": "tomato soup can", "010_potted_meat_can": "potted meat can",
    "007_tuna_fish_can": "tuna fish can", "014_lemon": "lemon", "012_strawberry": "strawberry",
    "038_padlock": "padlock", "065-c_cups": "cup", "073-d_lego_duplo": "lego brick",
}
INSTRUCTIONS = [
    "put the {obj} in the bowl",
    "place the {obj} into the bowl",
    "pick up the {obj} and put it in the bowl",
    "move the {obj} into the bowl",
    "drop the {obj} into the bowl",
]
CUBE_HALF = 0.02
BOWL_ID = "024_bowl"
BOWL_R = 0.081  # outer radius at the rim (bbox 162 mm)
BOWL_IN_R = 0.065  # an object centre within this horizontal distance of the axis is inside the bowl
REGION_X = (0.32, 0.50)  # base frame, m
REGION_Y = (-0.16, 0.16)
MAX_EPISODE_STEPS = 200


def _bounds_of(actor_obj) -> np.ndarray:
    mesh = actor_obj.get_first_collision_mesh(to_world_frame=False)
    return np.asarray(mesh.bounding_box.bounds)  # (2, 3) in the actor frame


# reward grasp test (compute_dense_reward), see evaluate()
GRASP_REWARD_MAX_ANGLE = 45.0  # deg between each pad's contact force and its opening direction (ManiSkill: 85)
GRASP_REWARD_MIN_GAP_RATIO = 0.7  # pad gap / object's smallest horizontal extent; lifted grasps: >= 0.79


@register_env("EnlightPutInBowl-v1", max_episode_steps=MAX_EPISODE_STEPS)
class EnlightPutInBowlEnv(EnlightTaskBase):
    init_arm_qpos = READY_Q  # tool 0.30 m above the table (datagen/agents/enlight.py); +-0.02 rad noise

    def __init__(self, *args, level: str = "L0", object_ids: list[str] | None = None, reward_version: int = 2, **kwargs):
        assert level in LEVELS, level
        assert reward_version in (1, 2), reward_version
        self.level = level
        self.reward_version = reward_version
        self.object_ids = list(object_ids) if object_ids is not None else list(LEVELS[level])
        super().__init__(*args, **kwargs)

    # ------------------------------------------------------------------ scene
    def _load_scene(self, options: dict):
        self._build_cell()
        ids = self._batched_episode_rng.choice(self.object_ids, replace=True)
        self.model_ids = [str(x) for x in ids]
        self._objs: list[Actor] = []
        for i, mid in enumerate(self.model_ids):
            if mid == "cube":
                b = self.scene.create_actor_builder()
                b.add_box_collision(half_size=[CUBE_HALF] * 3)
                b.add_box_visual(half_size=[CUBE_HALF] * 3, material=sapien.render.RenderMaterial(base_color=[0.85, 0.1, 0.1, 1]))
            else:
                b = actors.get_actor_builder(self.scene, id=f"ycb:{mid}")
            b.initial_pose = sapien.Pose(p=[0.0, 0.3 + 0.2 * i, 0.1])
            b.set_scene_idxs([i])
            self._objs.append(b.build(name=f"{mid}-{i}"))
            self.remove_from_state_dict_registry(self._objs[-1])
        self.obj = Actor.merge(self._objs, name="object")
        self.add_to_state_dict_registry(self.obj)
        bb = actors.get_actor_builder(self.scene, id=f"ycb:{BOWL_ID}")
        bb.initial_pose = sapien.Pose(p=[0.0, -0.3, 0.1])
        self.bowl = bb.build(name="bowl")

    def _after_reconfigure(self, options: dict):
        lo_z, reach3, rad, minw = [], [], [], []
        for o in self._objs:
            bnd = _bounds_of(o)
            ext = bnd[1] - bnd[0]
            lo_z.append(-bnd[0, 2])  # origin height above the table when resting in the canonical pose
            reach3.append(float(np.max(np.linalg.norm(np.stack(np.meshgrid(*bnd.T), -1).reshape(-1, 3), axis=1))))
            rad.append(0.5 * float(np.hypot(ext[0], ext[1])))
            minw.append(float(min(ext[0], ext[1])))
        self.obj_rest_z = common.to_tensor(lo_z, device=self.device).float()
        self.obj_reach = common.to_tensor(reach3, device=self.device).float()  # max distance origin -> bbox corner
        self.obj_radius = common.to_tensor(rad, device=self.device).float()
        self.obj_min_width = common.to_tensor(minw, device=self.device).float()
        bnd = _bounds_of(self.bowl)
        self.bowl_rest_z = float(-bnd[0, 2])
        self.bowl_height = float(bnd[1, 2] - bnd[0, 2])
        self.bowl_radius = float(0.5 * max(bnd[1, 0] - bnd[0, 0], bnd[1, 1] - bnd[0, 1]))  # rim, 81 mm
        self.instruction_templates = INSTRUCTIONS

    # ------------------------------------------------------------------ episode
    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self._initialize_cell(env_idx)
            base = torch.as_tensor(C.enlight_base_world(), dtype=torch.float32)
            r_obj = self.obj_radius[env_idx]
            # rejection sampling of (object, bowl) positions with a minimum distance
            need = BOWL_R + r_obj + 0.02
            po = torch.zeros((b, 2))
            pb = torch.zeros((b, 2))
            todo = torch.ones(b, dtype=torch.bool)
            for _ in range(50):
                n = int(todo.sum())
                if n == 0:
                    break
                cand_o = self._sample_xy(n)
                cand_b = self._sample_xy(n)
                ok = torch.linalg.norm(cand_o - cand_b, dim=1) >= need[todo]
                idx = torch.nonzero(todo).reshape(-1)[ok]
                po[idx] = cand_o[ok]
                pb[idx] = cand_b[ok]
                todo[idx] = False
            if todo.any():  # fallback: opposite ends of the y range
                po[todo] = torch.tensor([0.41, REGION_Y[1] - 0.04])
                pb[todo] = torch.tensor([0.41, REGION_Y[0] + 0.08])
            yaw = torch.rand(b) * 2 * np.pi
            q = torch.stack([torch.cos(yaw / 2), torch.zeros(b), torch.zeros(b), torch.sin(yaw / 2)], dim=1)
            xyz = torch.zeros((b, 3))
            xyz[:, :2] = po + base[:2]
            xyz[:, 2] = self.obj_rest_z[env_idx] + 1e-3
            self.obj.set_pose(Pose.create_from_pq(xyz, q))
            bxyz = torch.zeros((b, 3))
            bxyz[:, :2] = pb + base[:2]
            bxyz[:, 2] = self.bowl_rest_z + 1e-3
            self.bowl.set_pose(Pose.create_from_pq(bxyz, torch.tensor([1.0, 0, 0, 0]).repeat(b, 1)))
            if not hasattr(self, "instruction_idx"):
                self.instruction_idx = torch.zeros(self.num_envs, dtype=torch.long, device="cpu")
            self._draw_instructions(env_idx, len(INSTRUCTIONS))

    def _sample_xy(self, n: int) -> torch.Tensor:
        x = REGION_X[0] + torch.rand(n) * (REGION_X[1] - REGION_X[0])
        y = REGION_Y[0] + torch.rand(n) * (REGION_Y[1] - REGION_Y[0])
        return torch.stack([x, y], dim=1)

    def instructions(self) -> list[str]:
        """Language instruction of every parallel environment for the current episode."""
        return [INSTRUCTIONS[int(self.instruction_idx[i])].format(obj=OBJECT_NAMES[self.model_ids[i]]) for i in range(self.num_envs)]

    # ------------------------------------------------------------------ success
    def _gripper_object_contact(self) -> torch.Tensor:
        f = torch.zeros(self.num_envs, device=self.device)
        for link in (self.agent.finger1_link, self.agent.finger2_link, self.agent.gripper_base):
            f = f + torch.linalg.norm(self.scene.get_pairwise_contact_forces(link, self.obj), dim=1)
        return f > 1e-3

    def evaluate(self):
        op = self.obj.pose.p
        bp = self.bowl.pose.p
        horiz = torch.linalg.norm(op[:, :2] - bp[:, :2], dim=1)
        rim_z = bp[:, 2] - self.bowl_rest_z + self.bowl_height
        touch_bowl = torch.linalg.norm(self.scene.get_pairwise_contact_forces(self.obj, self.bowl), dim=1) > 1e-3
        touch_table = torch.linalg.norm(self.scene.get_pairwise_contact_forces(self.obj, self.table_scene.table), dim=1) > 1e-3
        slow = (torch.linalg.norm(self.obj.linear_velocity, dim=1) < 0.05) & (torch.linalg.norm(self.obj.angular_velocity, dim=1) < 1.0)
        in_bowl = (horiz <= BOWL_IN_R) & (op[:, 2] <= rim_z + self.obj_rest_z) & touch_bowl & ~touch_table
        rests = in_bowl & slow
        is_grasped = self.agent.is_grasping(self.obj)
        # the reward's grasp: ManiSkill's is_grasping test lets a policy collect the grasp reward by pressing the
        # closed, slightly tilted fingers onto the cube; hence a stricter contact angle and a pad gap that fits the
        # object (every lifted grasp of the analytical L2 demonstrations passes both)
        grasp_valid = (self.agent.is_grasping(self.obj, max_angle=GRASP_REWARD_MAX_ANGLE)
                       & (self.agent.gripper_width >= GRASP_REWARD_MIN_GAP_RATIO * self.obj_min_width))
        open_gap = torch.clamp(self.obj_min_width + 0.01, max=0.095)
        gripper_open = self.agent.gripper_width >= open_gap
        obj_high = op[:, 2] + self.obj_reach  # upper bound of the object's highest point, any orientation
        tcp_above = self.agent.tcp_pose.p[:, 2] >= obj_high + 0.03
        clear = ~self._gripper_object_contact() & tcp_above
        static = self.agent.is_static(0.2)
        now = rests & gripper_open & clear & static
        success = self._update_streak(now)
        return {
            "success": success,
            "success_now": now,
            "obj_in_bowl": in_bowl,
            "obj_rests_in_bowl": rests,
            "is_grasped": is_grasped,
            "grasp_valid": grasp_valid,
            "gripper_open": gripper_open,
            "gripper_clear": clear,
            "is_robot_static": static,
            "success_streak": self._success_streak.clone(),
        }

    # ------------------------------------------------------------------ observations and reward
    def _get_obs_extra(self, info: dict):
        obs = dict(self.robot_state_bridge())
        obs["is_grasped"] = info["is_grasped"]
        if "state" in self.obs_mode:
            obj_pose = self.obj.pose.raw_pose.clone()
            obj_pose[:, :3] = self.to_base(obj_pose[:, :3])
            obs.update(
                obj_pose=obj_pose,  # base frame [x, y, z, qw, qx, qy, qz]
                bowl_pos=self.to_base(self.bowl.pose.p),
                tcp_to_obj_pos=self.obj.pose.p - self.agent.tcp_pose.p,
                obj_to_bowl_pos=self.bowl.pose.p - self.obj.pose.p,
                obj_min_width=self.obj_min_width[:, None],
            )
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        """Stages (max 10): reach (1), grasp (1), carry over the bowl (2), in the bowl (2), release (1),
        retreat (1), static (2); success = 10. Small penalties on action changes and arm joint speeds
        (motion that an arm controller can follow).

        reward_version 2 (default). Version 1 rewards carrying the object to 3 cm above the rim but nothing before
        the object touches the bowl, so letting go loses the grasp and carry terms (from about 4 to about 1) until
        the object lands; a PPO policy trained with it held the cube over the bowl. Version 2 adds, while the object's centre is horizontally inside the
        bowl and above its bottom without touching the table ("over"): the grasp and carry terms count as if
        grasped, and opening the gripper beyond the object's smallest width earns up to +1. Before the object is in
        the bowl the reward stays at most 5, below the in-bowl stages (at least 6). The success predicate is
        unchanged."""
        tcp = self.agent.tcp_pose.p
        op = self.obj.pose.p
        bp = self.bowl.pose.p
        grasped = info["grasp_valid"].float()
        in_bowl = info["obj_in_bowl"].float()
        reach = 1 - torch.tanh(5 * torch.linalg.norm(tcp - op, dim=1))
        above = bp.clone()
        above[:, 2] = bp[:, 2] - self.bowl_rest_z + self.bowl_height + self.obj_rest_z + 0.03
        carry = 1 - torch.tanh(5 * torch.linalg.norm(op - above, dim=1))
        release = (1 - grasped) * info["gripper_open"].float()
        retreat = info["gripper_clear"].float()
        static = 1 - torch.tanh(5 * torch.linalg.norm(self.agent.arm_qvel, dim=1))
        if self.reward_version >= 2:
            bottom_z = bp[:, 2] - self.bowl_rest_z
            touch_table = torch.linalg.norm(self.scene.get_pairwise_contact_forces(self.obj, self.table_scene.table), dim=1) > 1e-3
            over = ((torch.linalg.norm(op[:, :2] - bp[:, :2], dim=1) <= BOWL_IN_R) & (op[:, 2] >= bottom_z) & ~touch_table).float()
            held = torch.maximum(grasped, over)
            openness = torch.clamp((self.agent.gripper_width - self.obj_min_width) / 0.01, 0.0, 1.0)
            pre = reach + held + 2 * carry * held + over * openness
        else:
            pre = reach + grasped + 2 * carry * grasped
        r = torch.where(in_bowl > 0, 4 + 2 * in_bowl + release + retreat * release + 2 * static * release * retreat, pre)
        if action is not None:
            r = r - 0.05 * self._action_change(action)
        r = r - 0.01 * torch.linalg.norm(self.agent.arm_qvel, dim=1)
        r[info["success"]] = 10.0
        return r

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 10.0
