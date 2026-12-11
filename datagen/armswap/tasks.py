"""Arm-swap task variants: the bowl and drawer tasks of datagen/tasks/ in the table_pad cell (cell.py), with either
robot:
    ArmSwapPutInBowl-v1    robot="enlight" (Enlight L + Grav on its pad; conditions B and C) or "franka" (the DROID
    ArmSwapCloseDrawer-v1  robot, condition A; no Enlight, no pad)
The classes of datagen/tasks/ are not changed; these subclasses change only the following.
  - Cell: C.use_cell("table_pad") (importing this module selects it for the process). Robot placement, start
    configuration (no joint noise; the scene builder's noise draw is kept, with zero amplitude, so that both robots
    consume the same random numbers), DROID-geometry cameras (cell.py; the exterior camera is fixed, no jitter),
    shadows on (ManiSkill's directional light with shadow maps).
  - Scene laid out in the virtual Franka's frame: the same seed gives the same object, poses and drawer in every
    condition (tests in datagen/tests/test_armswap.py).
      bowl: object position uniform in x_F 0.48-0.62 m, bowl position in x_F 0.43-0.58 m, both y_F -0.16..0.16 m
            (OBJECT_REGION_F, BOWL_REGION_F: both robots reach them with every grasp yaw at the heights each needs,
            reach_maps.py); objects: the 4 cm cube and the three L1 objects, drawn per seed;
      drawer: close_drawer.py's layout rules with the reach annulus of the Enlight in this cell, REACH_R_PAD (measured:
            radius 0.25-0.55 m at handle height for the push pose, 5 cm joint margin; 1.5-4 cm margins kept).
  - Episode limit EPISODE_STEPS = 450 (30 s) for both tasks; one fixed instruction per task (INSTRUCTION).
  - The Enlight variant carries the Ghost (ghost.py) and renders three image sets from one state (capture()):
      raw      the scene as it is;
      swapped  Enlight, Grav and pad not rendered (their render bodies disabled), the ghost rendered;
      absent   neither robot (for the checks of the swap, swap_views.py).
"""

from __future__ import annotations

import numpy as np
import sapien
import torch

from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder

from datagen import config as C
from datagen.armswap import cell, robotiq
from datagen.armswap import enlight_fl  # noqa: F401  (registers enlight_l_grav_fl)
from datagen.armswap import franka_robotiq as FR
from datagen.armswap.ghost import Ghost
from datagen.agents.enlight import gripper_qpos
from datagen.tasks import close_drawer as CD
from datagen.tasks import put_in_bowl as PB

C.use_cell("table_pad")

EPISODE_STEPS = 450
ROBOT_UIDS = {"enlight": "enlight_l_grav_fl", "franka": "panda_robotiq_droid"}
GRAV_START_GAP = 0.085  # the bridge's open width (alignment.yaml gripper_mapping.open_width_m)
# Work area in the virtual Franka's frame (x_F, y_F), from the reach maps (reach_maps.py, both robots, every grasp yaw):
# the object where both reach the table up to the lift height (0.02-0.20 m), the bowl where both reach the transport,
# release and retreat heights (0.10-0.25 m; the Enlight's reach at 0.25 m ends at x_F 0.575 for |y_F| <= 0.20).
OBJECT_REGION_F = ((0.48, 0.62), (-0.16, 0.16))
BOWL_REGION_F = ((0.43, 0.58), (-0.16, 0.16))
BOWL_OBJECTS = ["cube"] + PB.LEVELS["L1"]
INSTRUCTION = {"bowl": "put the {obj} in the bowl", "drawer": "close the drawer"}
REACH_R_PAD = (0.29, 0.535)
FALLBACK_PC_PAD = (0.52, 0.0)
PAD_COLOR = [0.30, 0.30, 0.32, 1.0]


class ArmSwapSceneBuilder(TableSceneBuilder):
    def __init__(self, env, robot: str):
        super().__init__(env, robot_init_qpos_noise=0.0)
        self.robot = robot
        self.pad = None

    def build(self):
        super().build()
        if self.robot == "enlight":
            hs = C.params()["pedestal_half_size"]
            base = C.enlight_base_world()
            b = self.scene.create_actor_builder()
            b.add_box_collision(half_size=hs)
            b.add_box_visual(half_size=hs, material=sapien.render.RenderMaterial(base_color=PAD_COLOR))
            b.initial_pose = sapien.Pose(p=[base[0], base[1], base[2] - hs[2]])
            self.pad = b.build_kinematic(name="enlight_pad")
            self.scene_objects.append(self.pad)

    def initialize(self, env_idx: torch.Tensor):
        super().initialize(env_idx)
        b = len(env_idx)
        _ = torch.rand((b, 7))  # the scene builder's joint-noise draw (EnlightTableSceneBuilder), amplitude 0 here
        if self.robot == "enlight":
            q = np.concatenate([cell.start_q_enlight(), gripper_qpos(GRAV_START_GAP)])
            base = C.enlight_base_world()
        else:
            q = np.concatenate([cell.start_q_franka(), FR.gripper_joint_qpos(robotiq.GAP_OPEN)])
            base = cell.franka_base_world()
        self.env.agent.reset(torch.as_tensor(q, dtype=torch.float32)[None].repeat(b, 1))
        self.env.agent.robot.set_pose(sapien.Pose(p=base.tolist()))


class ArmSwapMixin:
    exterior_jitter = False
    SUPPORTED_ROBOTS = list(ROBOT_UIDS.values())

    def __init__(self, *args, robot: str = "enlight", **kwargs):
        C.use_cell("table_pad")
        assert robot in ROBOT_UIDS, robot
        self.robot_kind = robot
        kwargs.setdefault("enable_shadow", True)
        kwargs.setdefault("reconfiguration_freq", 1)
        super().__init__(*args, robot_uids=ROBOT_UIDS[robot], robot_init_qpos_noise=0.0, **kwargs)

    # ------------------------------------------------------------------ cell
    def _load_agent(self, options: dict):
        base = C.enlight_base_world() if self.robot_kind == "enlight" else cell.franka_base_world()
        self._rb_enlight = None  # a reconfiguring reset rebuilds the robot and the pad: drop their old render bodies
        BaseEnv._load_agent(self, options, sapien.Pose(p=base.tolist()))

    def _build_cell(self):
        self.table_scene = ArmSwapSceneBuilder(self, self.robot_kind)
        self.table_scene.build()
        self.exterior_mount = self.scene.create_actor_builder().build_kinematic(name="exterior_camera_mount")
        self._rb_enlight = None
        self.ghost = None
        if self.robot_kind == "enlight":
            self.ghost = Ghost(self.scene, cell.franka_base_world())
            for a in self.ghost.actors.values():
                self.remove_from_state_dict_registry(a)

    @property
    def _default_sensor_configs(self):
        w, h = cell.image_wh()
        return [CameraConfig(uid="exterior", pose=sapien.Pose(), width=w, height=h, intrinsic=cell.intrinsic(),
                             near=0.01, far=10.0, mount=self.exterior_mount)]

    @property
    def _default_human_render_camera_configs(self):
        from mani_skill.utils import sapien_utils

        pose = sapien_utils.look_at(eye=[0.45, -0.75, 0.55], target=[-0.05, 0.0, 0.08])
        return CameraConfig("render_camera", pose, 448, 336, np.deg2rad(55), 0.01, 100)

    def _initialize_cell(self, env_idx: torch.Tensor):
        super()._initialize_cell(env_idx)
        self.exterior_mount.set_pose(cell.cv_to_sapien_pose(cell.exterior_cam_world_cv()))

    def instructions(self) -> list[str]:
        return [self.instruction_text(i) for i in range(self.num_envs)]

    # ------------------------------------------------------------------ per-sub-step log (check_cell.py)
    substep_log = None  # set to a list to record, after every physics sub-step: tool position (world), the arm
    # controller's last measured contact force (N) and, in the bowl task, the bowl's speed (m/s)

    def _after_simulation_step(self):
        super()._after_simulation_step()
        if self.substep_log is not None:
            arm = self.agent.controller.controllers["arm"]
            lim = getattr(arm, "limiter", None)
            f = float(np.linalg.norm(lim.contact_force())) if lim is not None else float("nan")
            row = {"tcp": self.agent.tcp_pose.p[0].cpu().numpy().copy(), "force": f,
                   "offset": float(np.linalg.norm(lim.offset)) if lim is not None else 0.0}
            if hasattr(self, "bowl"):
                row["bowl_speed"] = float(torch.linalg.norm(self.bowl.linear_velocity[0]))
            self.substep_log.append(row)

    def arm_limiter(self):
        return getattr(self.agent.controller.controllers["arm"], "limiter", None)

    # ------------------------------------------------------------------ frames
    def franka_frame(self, p_world: np.ndarray) -> np.ndarray:
        return np.asarray(p_world, dtype=float) - cell.franka_base_world()

    # ------------------------------------------------------------------ rendering of raw / swapped / absent images
    def _enlight_render_bodies(self) -> list:
        if getattr(self, "_rb_enlight", None) is None:
            rbs = []
            for link in self.agent.robot.links:
                for obj in link._objs:
                    rb = obj.entity.find_component_by_type(sapien.render.RenderBodyComponent)
                    if rb is not None:
                        rbs.append(rb)
            if self.table_scene.pad is not None:
                for obj in self.table_scene.pad._objs:
                    rbs.append(obj.find_component_by_type(sapien.render.RenderBodyComponent))
            self._rb_enlight = rbs
        return self._rb_enlight

    def _set_robot_visible(self, visible: bool) -> None:
        for rb in self._enlight_render_bodies():
            if visible and not rb.is_enabled:
                rb.enable()
            elif not visible and rb.is_enabled:
                rb.disable()

    def capture(self, mode: str = "raw", segmentation: bool = False, cams=None, position: bool = False) -> dict:
        """Images of the sensor cameras at the current state: {uid: {"rgb": (H, W, 3) uint8, "seg": (H, W) int,
        "position": (H, W, 3) int16, OpenGL camera frame in mm (only with position=True)}}.
        mode: raw (as simulated), swapped (Enlight, Grav and pad not rendered, ghost rendered at its last
        configuration), absent (neither). For the Franka variant only raw exists."""
        assert mode in ("raw", "swapped", "absent")
        if self.robot_kind == "franka":
            assert mode == "raw", "condition A has no swap"
        else:
            self._set_robot_visible(mode == "raw")
            (self.ghost.show if mode == "swapped" else self.ghost.hide)()
        try:
            self.scene.update_render(update_sensors=True, update_human_render_cameras=False)
            out = {}
            for uid, s in self.scene.sensors.items():
                if cams is not None and uid not in cams:
                    continue
                s.capture()
                o = s.get_obs(rgb=True, depth=False, segmentation=segmentation, position=position)
                d = {"rgb": o["rgb"][0].cpu().numpy().astype(np.uint8)}
                if segmentation:
                    d["seg"] = o["segmentation"][0, ..., 0].cpu().numpy().astype(np.int32)
                if position:
                    d["position"] = o["position"][0].cpu().numpy()
                out[uid] = d
            return out
        finally:
            if self.robot_kind == "enlight":
                self._set_robot_visible(True)
                self.ghost.hide()

    def robot_seg_ids(self) -> set[int]:
        """Segmentation ids of the Enlight's links and the pad (Enlight variant) or of the Franka's links."""
        ids = {int(l._objs[0].entity.per_scene_id) for l in self.agent.robot.links}
        if getattr(self.table_scene, "pad", None) is not None:
            ids |= {int(o.per_scene_id) for o in self.table_scene.pad._objs}
        return ids

    def ghost_seg_ids(self) -> set[int]:
        return {int(a._objs[0].per_scene_id) for a in self.ghost.actors.values()} if self.ghost else set()


@register_env("ArmSwapPutInBowl-v1", max_episode_steps=EPISODE_STEPS)
class ArmSwapPutInBowlEnv(ArmSwapMixin, PB.EnlightPutInBowlEnv):
    task = "bowl"

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("object_ids", BOWL_OBJECTS)
        kwargs.setdefault("level", "L1")
        super().__init__(*args, **kwargs)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        self._xy_calls = 0
        super()._initialize_episode(env_idx, options)

    def _sample_xy(self, n: int) -> torch.Tensor:
        """Positions sampled in the Franka frame, returned in the Enlight base frame of this cell (put_in_bowl.py's reset
        adds the Enlight base's world position). That reset draws candidates in pairs, object then bowl
        (put_in_bowl.py _initialize_episode): even calls sample OBJECT_REGION_F, odd calls BOWL_REGION_F
        (datagen/tests/test_armswap.py checks the result)."""
        (x0, x1), (y0, y1) = OBJECT_REGION_F if self._xy_calls % 2 == 0 else BOWL_REGION_F
        self._xy_calls += 1
        x = x0 + torch.rand(n) * (x1 - x0)
        y = y0 + torch.rand(n) * (y1 - y0)
        off = torch.as_tensor(C.enlight_base_world() - cell.franka_base_world(), dtype=torch.float32)
        return torch.stack([x - off[0], y - off[1]], dim=1)

    def instruction_text(self, i: int) -> str:
        return INSTRUCTION["bowl"].format(obj=PB.OBJECT_NAMES[self.model_ids[i]])


_LAYOUT_OK_V1 = CD.layout_ok  # close_drawer's own function (sample_layout_pad replaces CD.layout_ok while it runs)


def layout_ok_pad(psi, pc, opening, W, D):
    """close_drawer.layout_ok with this cell's reach annulus (REACH_R_PAD) instead of the pedestal cell's."""
    saved = CD.REACH_R
    CD.REACH_R = REACH_R_PAD
    try:
        return _LAYOUT_OK_V1(psi, pc, opening, W, D)
    finally:
        CD.REACH_R = saved


_SAMPLE_LAYOUT_V1 = CD.sample_layout  # close_drawer's own function (the drawer env replaces CD.sample_layout while it resets)


def sample_layout_pad(opening, W, D):
    """close_drawer.sample_layout with layout_ok_pad and FALLBACK_PC_PAD (checked by datagen/tests/test_armswap.py)."""
    saved_ok, saved_fb = CD.layout_ok, CD.FALLBACK_PC
    CD.layout_ok, CD.FALLBACK_PC = layout_ok_pad, FALLBACK_PC_PAD
    try:
        return _SAMPLE_LAYOUT_V1(opening, W, D)
    finally:
        CD.layout_ok, CD.FALLBACK_PC = saved_ok, saved_fb


@register_env("ArmSwapCloseDrawer-v1", max_episode_steps=EPISODE_STEPS)
class ArmSwapCloseDrawerEnv(ArmSwapMixin, CD.EnlightCloseDrawerEnv):
    task = "drawer"

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        saved = CD.sample_layout
        CD.sample_layout = sample_layout_pad
        try:
            super()._initialize_episode(env_idx, options)
        finally:
            CD.sample_layout = saved

    def instruction_text(self, i: int) -> str:
        return INSTRUCTION["drawer"]
