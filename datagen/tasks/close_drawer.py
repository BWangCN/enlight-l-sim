"""EnlightCloseDrawer-v1: push an open drawer closed.

The drawer unit is built procedurally in every parallel environment (one articulation per environment,
merged as ManiSkill does for heterogeneous objects): a fixed cabinet body (bottom, top, two sides, back; open
front) and one drawer on a prismatic joint (bottom, sides, back, a front panel and a bar handle on two
standoffs). Cabinet frame: origin at the centre of the bottom face, x out of the front, z up. The drawer
joint moves along the cabinet x axis: q = 0 closed (the lower limit is the stop), q > 0 open by q metres.

Work area. The layout is defined by the push that closes the drawer: the closed gripper, tool pointing down,
closing axis across the push direction, pushes the handle bar's front face at handle height. Push direction
u = (cos psi, sin psi) in the base frame (the front faces the robot up to +-YAW_DEG); P_c = the tool position
(base frame, horizontal) in contact with the handle when the drawer is closed. The stroke runs from 1 cm in
front of the handle of the open drawer (P_c - (q0 + PRE_PUSH) u) to the drawer 5 mm from closed
(P_c - END_OPEN u). A layout is accepted when the whole stroke lies inside the bridge's SafetyEnvelope
workspace box (1 cm margin) and inside REACH_R, the horizontal radii at
which tool-down poses at handle height have collision-free IK within the bridge's soft joint limits
(0.31-0.55 m: the reach measured by datagen/scripts/c4_reach.py, $DG_LOGS/c4/reach.json, is 0.284-0.571 m at
handle height for every azimuth, closed gripper, drawer yaw +-20 deg; REACH_R was set from a first, coarser
measurement, 0.30-0.56 m, with 1 cm margins, and keeps at least 1.5 cm inside the repository measurement),
and the cabinet stands on the table. The robot stands on its pedestal, so the reach at handle height is an
annulus: a drawer that faces the robot and opens 20 cm fits only in a band of a few cm in radius.

Randomisation: sizes when the scene is (re)configured, per environment (outer width 0.24-0.34 m, height
0.10-0.14 m, depth 0.26-0.32 m); per episode the initial opening q0 (uniform 0.05-0.20 m), psi (uniform +-20
deg) and P_c (uniform in the box PC_BOX, rejection-sampled against the constraints above), the robot's
initial joints (READY_Q: tool 0.30 m above the table; +-0.02 rad, common.py), the exterior camera jitter
(common.py) and the instruction template.

Success (held for SUCCESS_HOLD_STEPS = 5 consecutive steps, common.py): the drawer is within 1 cm of closed
(q <= 0.01 m) and the robot is static (arm joint speeds <= 0.2 rad/s). Episode limit 120 steps.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import sapien
import torch

from mani_skill.utils import common
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.articulation import Articulation
from mani_skill.utils.structs.pose import Pose

from datagen import config as C
from datagen.agents.enlight import READY_Q
from datagen.tasks.common import EnlightTaskBase

INSTRUCTIONS = ["close the drawer", "push the drawer closed", "shut the drawer", "push the drawer in", "close the open drawer"]
MAX_EPISODE_STEPS = 120
WIDTH = (0.24, 0.34)
HEIGHT = (0.10, 0.14)
DEPTH = (0.26, 0.32)
OPEN = (0.05, 0.20)
YAW_DEG = 20.0
CLOSED_TOL = 0.01
WALL = 0.012
FRONT_T = 0.015
# The handle bar stands 40 mm off the front panel: the gripper body (+-44 mm along the tool x axis, from 65.5
# mm above the tool point; the closed finger tips +-7.4 mm) then clears the front panel while the finger tips
# push the bar (measured on the collision meshes).
HANDLE_OUT = 0.04  # handle bar centre in front of the front panel
HANDLE_HALF = (0.006, 0.05, 0.006)
HANDLE_FACE = FRONT_T + HANDLE_OUT + HANDLE_HALF[0]  # handle front face in front of the cabinet's front plane
FINGER_LEAD = 0.0074  # closed finger tips: half extent along the tool x axis
PUSH_Z = 0.005  # tool point above the handle's centre line while pushing
PRE_PUSH = 0.01
END_OPEN = 0.005
REACH_R = (0.31, 0.55)  # m, horizontal radius from the base axis (reach 0.284-0.571, c4_reach.py)
PC_BOX = ((0.36, 0.56), (-0.25, 0.25))  # m, base frame, sampling box of P_c
TABLE_MARGIN = 0.01
WS_MARGIN = 0.01  # inside the bridge's SafetyEnvelope workspace box (base frame)
DENSITY = 500.0
JOINT_DAMPING = 10.0  # N s/m on the drawer joint
JOINT_FRICTION = 0.05
MAX_TRIES = 200
FALLBACK_PC = (0.535, 0.0)  # satisfies every constraint for psi = 0, any opening and size in range


def build_drawer_unit(scene, W: float, H: float, D: float, name: str, scene_idx: int):
    wood = sapien.render.RenderMaterial(base_color=[0.62, 0.45, 0.30, 1])
    front_mat = sapien.render.RenderMaterial(base_color=[0.80, 0.80, 0.78, 1])
    metal = sapien.render.RenderMaterial(base_color=[0.25, 0.25, 0.27, 1])
    b = scene.create_articulation_builder()
    body = b.create_link_builder()
    body.set_name("cabinet")
    t = WALL

    def box(link, half, p, mat):
        link.add_box_collision(pose=sapien.Pose(p), half_size=half, density=DENSITY)
        link.add_box_visual(pose=sapien.Pose(p), half_size=half, material=mat)

    box(body, [D / 2, W / 2, t / 2], [0, 0, t / 2], wood)
    box(body, [D / 2, W / 2, t / 2], [0, 0, H - t / 2], wood)
    box(body, [D / 2, t / 2, H / 2], [0, W / 2 - t / 2, H / 2], wood)
    box(body, [D / 2, t / 2, H / 2], [0, -(W / 2 - t / 2), H / 2], wood)
    box(body, [t / 2, W / 2, H / 2], [-D / 2 + t / 2, 0, H / 2], wood)
    drawer = b.create_link_builder(body)
    drawer.set_name("drawer")
    c = 0.003
    wd, hd, dd = W - 2 * t - 2 * c, H - 2 * t - 2 * c, D - t - c
    # drawer frame: at the centre of the cabinet's front opening when closed
    box(drawer, [dd / 2, wd / 2, t / 2], [-dd / 2, 0, -hd / 2 + t / 2], wood)
    box(drawer, [dd / 2, t / 2, hd * 0.35], [-dd / 2, wd / 2 - t / 2, -hd / 2 + hd * 0.35], wood)
    box(drawer, [dd / 2, t / 2, hd * 0.35], [-dd / 2, -(wd / 2 - t / 2), -hd / 2 + hd * 0.35], wood)
    box(drawer, [t / 2, wd / 2, hd * 0.35], [-dd + t / 2, 0, -hd / 2 + hd * 0.35], wood)
    box(drawer, [FRONT_T / 2, W / 2 - 0.002, H / 2 - 0.002], [FRONT_T / 2, 0, 0], front_mat)
    box(drawer, list(HANDLE_HALF), [FRONT_T + HANDLE_OUT, 0, 0], metal)
    for s in (-1, 1):
        box(drawer, [HANDLE_OUT / 2, 0.006, 0.006], [FRONT_T + HANDLE_OUT / 2, s * (HANDLE_HALF[1] - 0.01), 0], metal)
    drawer.set_joint_name("drawer_joint")
    drawer.set_joint_properties(
        type="prismatic",
        limits=[[0.0, dd - 0.03]],
        pose_in_parent=sapien.Pose([D / 2, 0, H / 2]),
        pose_in_child=sapien.Pose(),
        friction=JOINT_FRICTION,
        damping=JOINT_DAMPING,
    )
    b.initial_pose = sapien.Pose(p=[0.6, 0.6, 0.0])
    b.set_scene_idxs([scene_idx])
    return b.build(name=name, fix_root_link=True)


def _segment_min_radius(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Smallest distance of the segments a->b (n, 2) from the origin."""
    d = b - a
    t = (-(a * d).sum(1) / (d * d).sum(1).clamp(min=1e-12)).clamp(0, 1)
    return torch.linalg.norm(a + t[:, None] * d, dim=1)


def layout_ok(psi: torch.Tensor, pc: torch.Tensor, opening: torch.Tensor, W: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
    """The constraints of the work area (module docstring), base frame, per candidate."""
    u = torch.stack([torch.cos(psi), torch.sin(psi)], dim=1)
    start = pc - (opening + PRE_PUSH)[:, None] * u
    end = pc - END_OPEN * u
    ok = (_segment_min_radius(start, end) >= REACH_R[0]) & (torch.linalg.norm(start, dim=1) <= REACH_R[1])
    ok &= torch.linalg.norm(end, dim=1) <= REACH_R[1]
    ws_lo, ws_hi = C.safety_config().workspace_min, C.safety_config().workspace_max
    for pt in (start, end):  # the stroke is a segment: inside the (convex) workspace box if both ends are
        ok &= (pt[:, 0] >= ws_lo[0] + WS_MARGIN) & (pt[:, 0] <= ws_hi[0] - WS_MARGIN)
        ok &= (pt[:, 1] >= ws_lo[1] + WS_MARGIN) & (pt[:, 1] <= ws_hi[1] - WS_MARGIN)
    lo, hi = C.table_box_base()
    perp = torch.stack([-u[:, 1], u[:, 0]], dim=1)
    origin = pc + (FINGER_LEAD + HANDLE_FACE + D / 2)[:, None] * u
    for su in (-1, 1):
        for sp in (-1, 1):
            corner = origin + su * (D / 2)[:, None] * u + sp * (W / 2)[:, None] * perp
            ok &= (corner[:, 0] >= lo[0] + TABLE_MARGIN) & (corner[:, 0] <= hi[0] - TABLE_MARGIN)
            ok &= (corner[:, 1] >= lo[1] + TABLE_MARGIN) & (corner[:, 1] <= hi[1] - TABLE_MARGIN)
    return ok


def sample_layout(opening: torch.Tensor, W: torch.Tensor, D: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rejection-sample (psi, P_c) for every environment; returns psi (n,), P_c (n, 2) and whether a sample
    was found (else the fallback layout, psi = 0 and P_c = FALLBACK_PC, which satisfies the constraints)."""
    n = len(opening)
    psi = torch.zeros(n)
    pc = torch.tensor(FALLBACK_PC, dtype=torch.float32).repeat(n, 1)
    found = torch.zeros(n, dtype=torch.bool)
    for _ in range(MAX_TRIES):
        todo = torch.nonzero(~found).reshape(-1)
        if len(todo) == 0:
            break
        m = len(todo)
        cand_psi = (torch.rand(m) * 2 - 1) * np.deg2rad(YAW_DEG)
        cand_pc = torch.stack([PC_BOX[0][0] + torch.rand(m) * (PC_BOX[0][1] - PC_BOX[0][0]),
                               PC_BOX[1][0] + torch.rand(m) * (PC_BOX[1][1] - PC_BOX[1][0])], dim=1)
        ok = layout_ok(cand_psi, cand_pc, opening[todo], W[todo], D[todo])
        idx = todo[ok]
        psi[idx] = cand_psi[ok]
        pc[idx] = cand_pc[ok]
        found[idx] = True
    return psi, pc, found


@register_env("EnlightCloseDrawer-v1", max_episode_steps=MAX_EPISODE_STEPS)
class EnlightCloseDrawerEnv(EnlightTaskBase):
    init_arm_qpos = READY_Q  # tool 0.30 m above the table (datagen/agents/enlight.py); +-0.02 rad noise

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    # ------------------------------------------------------------------ scene
    def _load_scene(self, options: dict):
        self._build_cell()
        rng = self._batched_episode_rng
        Ws = rng.uniform(*WIDTH)
        Hs = rng.uniform(*HEIGHT)
        Ds = rng.uniform(*DEPTH)
        self.unit_sizes = np.stack([Ws, Hs, Ds], axis=1)  # (N, 3) width, height, depth
        arts = [build_drawer_unit(self.scene, float(Ws[i]), float(Hs[i]), float(Ds[i]), f"drawer_unit-{i}", i)
                for i in range(self.num_envs)]
        for a in arts:
            self.remove_from_state_dict_registry(a)
        self.unit = Articulation.merge(arts, name="drawer_unit", merge_links=True)
        self.add_to_state_dict_registry(self.unit)
        self.drawer_link = self.unit.links_map["drawer"]
        self.cabinet_link = self.unit.links_map["cabinet"]

    def _after_reconfigure(self, options: dict):
        s = common.to_tensor(self.unit_sizes, device=self.device).float()
        self.unit_W, self.unit_H, self.unit_D = s[:, 0], s[:, 1], s[:, 2]

    # ------------------------------------------------------------------ episode
    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self._initialize_cell(env_idx)
            opening = OPEN[0] + torch.rand(b) * (OPEN[1] - OPEN[0])
            W = self.unit_W[env_idx].float().cpu()
            D = self.unit_D[env_idx].float().cpu()
            with torch.device("cpu"):
                psi, pc, found = sample_layout(opening.cpu(), W, D)
            psi, pc, D = psi.to(self.device), pc.to(self.device), D.to(self.device)
            u = torch.stack([torch.cos(psi), torch.sin(psi)], dim=1)
            base = torch.as_tensor(C.enlight_base_world(), dtype=torch.float32)
            origin_xy = pc + (FINGER_LEAD + HANDLE_FACE + D / 2)[:, None] * u + base[:2]
            p = torch.cat([origin_xy, torch.zeros((b, 1))], dim=1)
            yaw = psi + np.pi  # cabinet x axis = -u
            q = torch.stack([torch.cos(yaw / 2), torch.zeros(b), torch.zeros(b), torch.sin(yaw / 2)], dim=1)
            self.unit.set_pose(Pose.create_from_pq(p, q))
            self.unit.set_qpos(opening[:, None])
            self.unit.set_qvel(torch.zeros((b, 1)))
            if not hasattr(self, "init_opening"):
                self.init_opening = torch.zeros(self.num_envs, device=self.device)
                self.layout_found = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
                self.instruction_idx = torch.zeros(self.num_envs, dtype=torch.long, device="cpu")
            self.init_opening[env_idx] = opening.to(self.device)
            self.layout_found[env_idx] = found.to(self.device)
            self._draw_instructions(env_idx, len(INSTRUCTIONS))

    def instructions(self) -> list[str]:
        return [INSTRUCTIONS[int(self.instruction_idx[i])] for i in range(self.num_envs)]

    # ------------------------------------------------------------------ geometry helpers (world frame)
    @property
    def opening(self) -> torch.Tensor:
        return self.unit.get_qpos()[:, 0]

    def cabinet_x_axis(self) -> torch.Tensor:
        """Unit vector out of the drawer front (towards the robot); the push direction is its opposite."""
        return self.cabinet_link.pose.to_transformation_matrix()[:, :3, 0]

    def handle_face_pos(self) -> torch.Tensor:
        """Centre of the handle bar's front face (world frame)."""
        T = self.drawer_link.pose.to_transformation_matrix()
        return T[:, :3, 3] + T[:, :3, 0] * HANDLE_FACE

    def push_tcp_pos(self, clearance: float = 0.0) -> torch.Tensor:
        """Tool position (world frame) at which the closed finger tips touch the handle face (plus `clearance`
        in front of it), PUSH_Z above the handle's centre line."""
        p = self.handle_face_pos() + self.cabinet_x_axis() * (FINGER_LEAD + clearance)
        p[:, 2] += PUSH_Z
        return p

    # ------------------------------------------------------------------ success
    def evaluate(self):
        closed = self.opening <= CLOSED_TOL
        static = self.agent.is_static(0.2)
        now = closed & static
        success = self._update_streak(now)
        return {"success": success, "success_now": now, "drawer_closed": closed, "is_robot_static": static,
                "opening": self.opening.clone(), "success_streak": self._success_streak.clone()}

    # ------------------------------------------------------------------ observations and reward
    def _get_obs_extra(self, info: dict):
        obs = dict(self.robot_state_bridge())
        if "state" in self.obs_mode:
            obs.update(
                drawer_qpos=self.unit.get_qpos(),
                drawer_qvel=self.unit.get_qvel(),
                handle_pos=self.to_base(self.handle_face_pos()),
                cabinet_x_axis=self.cabinet_x_axis(),
                tcp_to_push_pos=self.push_tcp_pos() - self.agent.tcp_pose.p,
            )
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        """Reach the push point in front of the handle (1), push progress (4), closed (2), static when closed
        (2); success = 10. Small penalties on action changes and arm joint speeds."""
        tcp = self.agent.tcp_pose.p
        reach = 1 - torch.tanh(5 * torch.linalg.norm(tcp - self.push_tcp_pos(), dim=1))
        progress = 1 - torch.clamp(self.opening / self.init_opening.clamp(min=1e-3), 0, 1)
        closed = info["drawer_closed"].float()
        static = 1 - torch.tanh(5 * torch.linalg.norm(self.agent.arm_qvel, dim=1))
        r = reach + 4 * progress + 2 * closed + 2 * static * closed
        if action is not None:
            r = r - 0.05 * self._action_change(action)
        r = r - 0.01 * torch.linalg.norm(self.agent.arm_qvel, dim=1)
        r[info["success"]] = 10.0
        return r

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 10.0
