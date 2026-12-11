"""Motion-planning solver for the Enlight L + Grav.

Adapted, by subclassing, from ManiSkill 3.0.1 (62ff3a5) mani_skill/examples/motionplanning/:
two_finger_gripper/motionplanner.py (TwoFingerGripperMotionPlanningSolver) and xarm6/motionplanner.py
(XArm6RobotiqMotionPlanningSolver, which in the installed version only sets CLOSED = 0.81 and OPEN = 0). The
upstream planning calls (plan_screw tried twice, RRTConnect via plan_qpos_to_pose with wrt_world=True,
velocity and acceleration limits scaled by 0.9, time step = the control period) are used unchanged.

Differences, all because of the Enlight + Grav and the bridge's conventions:
  - MOVE_GROUP = "grav_tcp": the planner moves the bridge's tool frame;
  - the gripper action is the pad gap in metres (pd_joint_pos): OPEN = 0.100, CLOSED = 0.0;
  - the planner loads enlight_l_grav_plan.urdf (arm joint limits = the bridge's soft limits,
    datagen/scripts/make_enlight_assets.py) instead of the simulation URDF, so no planned joint target lies
    outside what the bridge accepts;
  - the table and the Enlight's pedestal are collision objects of the planning world (upstream's Panda
    solutions model no table: the Panda's base is on it and its tool never goes near it at speed);
  - open_gripper / close_gripper: upstream steps 6 times (0.3 s at 20 Hz). The Grav moves at the speed the
    bridge commands (0.05 m/s), so these step until the gap has reached the command or stopped moving (the
    pads hold an object), up to the time the full ramp needs;
  - set_gripper(gap) pre-shapes the opening: the gap is applied with the next planned path (upstream's
    follow_path appends gripper_state to every step).
"""

from __future__ import annotations

import math

import mplib
import numpy as np
import sapien

from mani_skill.examples.motionplanning.two_finger_gripper.motionplanner import TwoFingerGripperMotionPlanningSolver
from mani_skill.utils.structs.pose import to_sapien_pose

from datagen import config as C
from datagen.agents import grav

TABLE_HALF, TABLE_CENTER = C.TABLE_HALF, C.TABLE_CENTER  # ManiSkill TableSceneBuilder collision box (datagen/config.py)


def build_grasp_pose(approaching: np.ndarray, closing: np.ndarray, center: np.ndarray) -> sapien.Pose:
    """Tool (grav_tcp) pose for a grasp: z = approaching (along the fingers), y = closing (the Grav opens along
    its y axis), x = y cross z. Same construction as ManiSkill's Panda.build_grasp_pose (panda_hand_tcp has the
    same axis convention)."""
    approaching = np.asarray(approaching, dtype=float)
    closing = np.asarray(closing, dtype=float)
    assert abs(1 - np.linalg.norm(approaching)) < 1e-3 and abs(1 - np.linalg.norm(closing)) < 1e-3
    assert abs(approaching @ closing) <= 1e-3
    ortho = np.cross(closing, approaching)
    T = np.eye(4)
    T[:3, :3] = np.stack([ortho, closing, approaching], axis=1)
    T[:3, 3] = center
    return sapien.Pose(T)


class EnlightMotionPlanningSolver(TwoFingerGripperMotionPlanningSolver):
    MOVE_GROUP = "grav_tcp"
    OPEN = grav.WIDTH_MAX
    CLOSED = 0.0

    def __init__(self, env, debug=False, vis=False, base_pose=None, visualize_target_grasp_pose=False,
                 print_env_info=False, joint_vel_limits=0.9, joint_acc_limits=0.9, add_cell_collision=True):
        if base_pose is None:
            base_pose = env.unwrapped.agent.robot.pose
        super().__init__(env, debug, vis, base_pose, visualize_target_grasp_pose, print_env_info,
                         joint_vel_limits, joint_acc_limits)
        self.gripper_speed, _ = C.grav_command_params()
        if add_cell_collision:
            self.add_cell_collision()

    def setup_planner(self):
        urdf = self.env_agent.urdf_path.replace(".urdf", "_plan.urdf")
        link_names = [link.get_name() for link in self.robot.get_links()]
        joint_names = [joint.get_name() for joint in self.robot.get_active_joints()]
        planner = mplib.Planner(
            urdf=urdf,
            srdf=urdf.replace(".urdf", ".srdf"),
            user_link_names=link_names,
            user_joint_names=joint_names,
            move_group=self.MOVE_GROUP,
        )
        planner.set_base_pose(np.hstack([self.base_pose.p, self.base_pose.q]))
        planner.joint_vel_limits = np.asarray(planner.joint_vel_limits) * self.joint_vel_limits
        planner.joint_acc_limits = np.asarray(planner.joint_acc_limits) * self.joint_acc_limits
        return planner

    def add_cell_collision(self):
        """Table and pedestal as boxes of the planning world (world frame)."""
        fcl = mplib.pymp.collision_detection.fcl
        table = fcl.CollisionObject(fcl.Box(*(2 * np.asarray(TABLE_HALF))), np.asarray(TABLE_CENTER), np.array([1.0, 0, 0, 0]))
        self.planner.set_normal_object("table", table)
        # the base link stands on the pedestal: its top is lowered by 1 cm here, otherwise every
        # configuration is "in collision" (base_link touches it)
        hs = np.asarray(C.params()["pedestal_half_size"], dtype=float)
        base = C.enlight_base_world()
        size = 2 * hs - np.array([0.0, 0.0, 0.01])
        ped = fcl.CollisionObject(fcl.Box(*size), np.array([base[0], base[1], base[2] - 0.01 - size[2] / 2]), np.array([1.0, 0, 0, 0]))
        self.planner.set_normal_object("pedestal", ped)

    # ------------------------------------------------------------------------------------------ gripper
    def measured_gap(self) -> float:
        return float(self.env_agent.gripper_width[0])

    def _gripper_steps(self, target: float, settle: int = 2) -> int:
        dist = abs(self.measured_gap() - target)
        return int(math.ceil(dist / (self.gripper_speed / self.base_env.control_freq))) + settle

    def _hold_and_move_gripper(self, gap: float, t: int | None):
        self.gripper_state = gap
        n_max = self._gripper_steps(gap) if t is None else t
        qpos = self.robot.get_qpos()[0, :7].cpu().numpy()
        out = None
        prev = self.measured_gap()
        still = 0
        for i in range(n_max):
            out = self.env.step(np.hstack([qpos, self.gripper_state]))
            self.elapsed_steps += 1
            if self.vis:
                self.base_env.render_human()
            g = self.measured_gap()
            still = still + 1 if abs(g - prev) < 2e-4 else 0
            prev = g
            if t is None and i >= 2 and (abs(g - gap) < 5e-4 or still >= 2):
                break
        return out

    def open_gripper(self, t=None, gripper_state=None):
        return self._hold_and_move_gripper(self.OPEN if gripper_state is None else gripper_state, t)

    def close_gripper(self, t=None, gripper_state=None):
        return self._hold_and_move_gripper(self.CLOSED if gripper_state is None else gripper_state, t)

    def set_gripper(self, gap: float) -> None:
        """Pre-shape: the next planned path carries this pad gap command."""
        self.gripper_state = float(np.clip(gap, grav.WIDTH_MIN, grav.WIDTH_MAX))

    # ------------------------------------------------------------------------------------------ planning
    def ik_ok(self, pose: sapien.Pose) -> bool:
        """Collision-free IK solution (planning world incl. table and pedestal) inside the soft limits."""
        pose = to_sapien_pose(pose)
        goal = self.planner.transform_goal_to_wrt_base(np.concatenate([pose.p, pose.q]))
        q0 = self.robot.get_qpos().cpu().numpy()[0]
        mask = [False] * 7 + [True] * (len(q0) - 7)
        status, _ = self.planner.IK(goal, q0, mask=mask)
        return status == "Success"
