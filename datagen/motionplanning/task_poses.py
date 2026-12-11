"""Key tool poses of the tasks from the simulator's ground truth, and their collision world.

Shared by the reset checks (datagen/scripts/check_resets.py) and the analytical generator, so that
the checks use exactly the poses the generator uses. Poses are sapien.Pose of grav_tcp in the WORLD frame;
the planner converts them to the base frame. All tasks grasp or push with the tool pointing straight down.

EnlightPutInBowl-v1 (index i = parallel environment):
  grasp       from the object's oriented bounding box (ManiSkill's compute_grasp_info_by_obb: approach the
              box axis closest to straight down, close across the shorter of the other two), tool point at
              the box centre (upstream's "center" is the box face the approach meets first), raised if needed to stay TOOL_Z_MARGIN above the bridge's lowest tool height
              (SafetyEnvelope workspace_min z);
  pre_grasp   the grasp pose PRE_GRASP_HEIGHT higher; the gripper is pre-shaped to the object width +
              PRESHAPE_MARGIN on the way (with the gripper fully open, the near finger of a small object next to
              the bowl reaches into the bowl's rim);
  above_bowl  the grasp orientation over the bowl's axis, the object's lowest point ABOVE_BOWL_CLEARANCE
              above the rim.
EnlightCloseDrawer-v1:
  tool x axis = the drawer front's outward normal (towards the robot, as in READY_Q), closing axis across the
  push direction, so that both closed finger tips push the handle bar;
  above_front 1 cm in front of the open drawer's handle, ABOVE_FRONT_HEIGHT higher;
  pre_push    1 cm in front of the open drawer's handle (close_drawer.PRE_PUSH), at handle height;
  push_end    the drawer END_OPEN from closed, finger tips PUSH_END_GAP off the handle face (an exact touch
              would count as a collision in the IK check).
"""

from __future__ import annotations

import numpy as np
import sapien
import sapien.physx as physx

from mani_skill.examples.motionplanning.base_motionplanner.utils import compute_grasp_info_by_obb, get_actor_obb

from datagen import config as C
from datagen.agents.enlight import GRIPPER_JOINTS, gripper_qpos
from datagen.motionplanning.enlight_solver import build_grasp_pose
from datagen.tasks import close_drawer as CD

DOWN = np.array([0.0, 0.0, -1.0])
TOOL_Z_MARGIN = 0.002
PRE_GRASP_HEIGHT = 0.08
ABOVE_BOWL_CLEARANCE = 0.03
ABOVE_FRONT_HEIGHT = 0.08
PUSH_END_GAP = 0.002
PRESHAPE_MARGIN = 0.02  # pad gap while approaching a grasp: object width + 2 cm (as the PickCube solver)


def tool_z_min_world() -> float:
    return float(C.safety_config().workspace_min[2] + C.enlight_base_world()[2])


def in_workspace(pose: sapien.Pose) -> bool:
    """Tool position inside the bridge's SafetyEnvelope workspace box (base frame)."""
    c = C.safety_config()
    p = np.asarray(pose.p) - C.enlight_base_world()
    return bool(np.all(p >= np.asarray(c.workspace_min) - 1e-9) and np.all(p <= np.asarray(c.workspace_max) + 1e-9))


# ------------------------------------------------------------------------------------------------ bowl task
def object_grasp(env, i: int = 0, target_closing=None) -> dict:
    """Top-down grasp of environment i's object; returns pose, width (box extent across the closing axis),
    closing axis and `below` (how far the object reaches below the tool point)."""
    u = env.unwrapped
    obj = u._objs[i]
    obb = get_actor_obb(obj)
    if target_closing is None:
        target_closing = u.agent.tcp.pose.to_transformation_matrix()[i, :3, 1].cpu().numpy()
    info = compute_grasp_info_by_obb(obb, approaching=DOWN, target_closing=target_closing, depth=0.0)
    # the box centre (info["center"] is moved to the box face the approach meets first)
    center = np.array(obb.primitive.transform, dtype=float)[:3, 3]
    center[2] = max(center[2], tool_z_min_world() + TOOL_Z_MARGIN)
    verts = np.asarray(obb.vertices)
    return dict(pose=build_grasp_pose(DOWN, info["closing"], center), width=float(info["extents"][1]),
                closing=np.asarray(info["closing"], dtype=float), below=float(center[2] - verts[:, 2].min()))


def bowl_task_poses(env, i: int = 0) -> dict:
    u = env.unwrapped
    g = object_grasp(env, i)
    grasp = g["pose"]
    pre = sapien.Pose(grasp.p + np.array([0, 0, PRE_GRASP_HEIGHT]), grasp.q)
    bp = u.bowl.pose.p[i].cpu().numpy()
    rim_z = float(bp[2] - u.bowl_rest_z + u.bowl_height)
    above = sapien.Pose(np.array([bp[0], bp[1], rim_z + ABOVE_BOWL_CLEARANCE + g["below"]]), grasp.q)
    return dict(pre_grasp=pre, grasp=grasp, above_bowl=above, width=g["width"], below=g["below"],
                preshape_gap=float(min(g["width"] + PRESHAPE_MARGIN, 0.100)))


def bowl_task_objects(env, i: int = 0) -> dict:
    """Collision objects of the bowl task: the object as its oriented bounding box, the bowl as a solid
    cylinder of its rim radius and height (a box would add corners 3.4 cm outside the rim)."""
    u = env.unwrapped
    obb = get_actor_obb(u._objs[i])
    Tb = np.eye(4)
    Tb[:3, 3] = u.bowl.pose.p[i].cpu().numpy() - np.array([0, 0, u.bowl_rest_z - u.bowl_height / 2])
    return {"object": ("box", np.asarray(obb.primitive.extents, dtype=float), np.asarray(obb.primitive.transform, dtype=float)),
            "bowl": ("cylinder", (float(u.bowl_radius), float(u.bowl_height)), Tb)}


# ------------------------------------------------------------------------------------------------ drawer task
def drawer_push_axes(env, i: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(push direction u, closing axis) in the world frame, both horizontal unit vectors."""
    x_cab = env.unwrapped.cabinet_x_axis()[i].cpu().numpy().astype(float)
    x_cab[2] = 0.0
    x_cab /= np.linalg.norm(x_cab)
    closing = np.cross(DOWN, x_cab)  # tool y = z x x with tool x = x_cab, tool z = down
    return -x_cab, closing


def drawer_task_poses(env, i: int = 0) -> dict:
    u = env.unwrapped
    push, closing = drawer_push_axes(env, i)
    q = float(u.opening[i])
    pre = u.push_tcp_pos(clearance=CD.PRE_PUSH)[i].cpu().numpy().astype(float)
    end = u.push_tcp_pos(clearance=PUSH_END_GAP)[i].cpu().numpy().astype(float) + (q - CD.END_OPEN) * push
    return dict(
        above_front=build_grasp_pose(DOWN, closing, pre + np.array([0, 0, ABOVE_FRONT_HEIGHT])),
        pre_push=build_grasp_pose(DOWN, closing, pre),
        push_end=build_grasp_pose(DOWN, closing, end),
        push_dir=push,
        opening=q,
    )


# ------------------------------------------------------------------------------------------------ collision world
def _boxes_of(component, T_shift: np.ndarray | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """(full size, world transform) of every box collision shape of a rigid component."""
    T_e = component.entity_pose.to_transformation_matrix()
    if T_shift is not None:
        T_e = T_shift @ T_e
    out = []
    for s in component.get_collision_shapes():
        if isinstance(s, physx.PhysxCollisionShapeBox):
            out.append((2 * np.asarray(s.half_size, dtype=float), T_e @ s.local_pose.to_transformation_matrix()))
    return out


def drawer_boxes(env, i: int = 0, opening: float | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Collision boxes of environment i's drawer unit, with the drawer at `opening` (default: as simulated)."""
    u = env.unwrapped
    boxes = _boxes_of(u.cabinet_link._objs[i])
    T = None
    if opening is not None:
        push, _ = drawer_push_axes(env, i)
        T = np.eye(4)
        T[:3, 3] = (float(u.opening[i]) - opening) * push
    return boxes + _boxes_of(u.drawer_link._objs[i], T)


def robot_qpos_with_gap(env, gap: float, i: int = 0) -> np.ndarray:
    """Current robot qpos (planner joint order) with the gripper joints set to pad gap `gap`."""
    u = env.unwrapped
    names = [j.name for j in u.agent.robot.get_active_joints()]
    assert names[7:] == list(GRIPPER_JOINTS), names
    q = u.agent.robot.get_qpos()[i].cpu().numpy().astype(float).copy()
    q[7:] = gripper_qpos(gap)
    return q


class IKChecker:
    """Collision-free IK inside the planning URDF's limits (the bridge's soft joint limits), with the cell
    (table, pedestal) and task objects as boxes. One mplib planner, reused across resets."""

    def __init__(self, env):
        from datagen.motionplanning.enlight_solver import EnlightMotionPlanningSolver

        self.solver = EnlightMotionPlanningSolver(env)
        self.planner = self.solver.planner
        self._names: set[str] = set()

    def set_objects(self, objects: dict[str, tuple]) -> None:
        """Replace the task objects of the planning world: name -> ("box", full size, T_world) or
        ("cylinder", (radius, height), T_world), the cylinder axis along the frame's z."""
        import mplib
        from transforms3d.quaternions import mat2quat

        fcl = mplib.pymp.collision_detection.fcl
        for name in self._names - set(objects):
            self.planner.remove_normal_object(name)
        for name, (kind, size, T) in objects.items():
            geom = fcl.Box(*size) if kind == "box" else fcl.Cylinder(*size)
            obj = fcl.CollisionObject(geom, np.asarray(T[:3, 3], dtype=float), mat2quat(np.asarray(T)[:3, :3]))
            self.planner.set_normal_object(name, obj)
        self._names = set(objects)

    def set_boxes(self, boxes: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
        self.set_objects({k: ("box", size, T) for k, (size, T) in boxes.items()})

    def ik(self, pose: sapien.Pose, q0: np.ndarray, n_init_qpos: int = 20):
        goal = self.planner.transform_goal_to_wrt_base(np.concatenate([pose.p, pose.q]))
        mask = [False] * 7 + [True] * (len(q0) - 7)
        status, sols = self.planner.IK(goal, q0, mask=mask, n_init_qpos=n_init_qpos)
        return status == "Success", (sols[0] if status == "Success" and len(sols) else None)
