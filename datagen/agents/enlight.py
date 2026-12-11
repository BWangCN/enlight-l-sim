"""Flexiv Enlight L + Grav as a ManiSkill 3 agent, uid ``enlight_l_grav``.

Robot model: $DG_ASSETS/enlight_l_grav/enlight_l_grav.urdf, generated from flexiv_description@4345ffd by
datagen/scripts/make_enlight_assets.py (the changes to the upstream URDF are listed there).

Conventions (the bridge's, bridge/core/interface.py and bridge/configs/alignment.yaml):
  - tool frame = grav_tcp (0.18 m from the flange along flange z), poses in the robot base frame
    (URDF base_link), [x, y, z, qw, qx, qy, qz], metres;
  - gripper state and command = pad gap in metres, 0 .. 0.100 (exact linkage relation, agents/grav.py);
  - joint limits for commands and IK = the bridge's soft limits (flexiv_description config/Enlight-L/
    joint_limits.yaml soft_lower/soft_upper, as in bridge/core/twin.py); drive force limits = URDF efforts.

Control modes: pd_joint_pos (absolute joint targets, rad), pd_joint_delta_pos (ManiSkill convention:
normalised [-1, 1] -> +-0.1 rad per step), pd_ee_delta_pose (ManiSkill PDEEPoseController on grav_tcp,
normalised [-1, 1] -> +-0.1 m / +-0.1 rad), pd_ee_pose (absolute tool pose in the base frame, quaternion,
agents/controllers.py). The last action element is the commanded pad gap: in metres (0 .. 0.100) in
pd_joint_pos and pd_ee_pose (the modes of the generators and datasets), normalised to [-1, 1] (-1 -> 0 m,
+1 -> 0.100 m) in the delta modes, like every other element of those modes (ManiSkill convention, for RL).
"""

from __future__ import annotations

import os
import pathlib
from copy import deepcopy

import numpy as np
import sapien
import torch
import yaml

from mani_skill.agents.base_agent import BaseAgent, Keyframe
from mani_skill.agents.controllers import (
    PassiveControllerConfig,
    PDEEPoseControllerConfig,
    PDJointPosControllerConfig,
    deepcopy_dict,
)
from mani_skill.agents.registration import register_agent
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import common, sapien_utils
from mani_skill.utils.structs.actor import Actor
from mani_skill.utils.structs.pose import Pose

from datagen.agents import grav
from datagen.agents.controllers import (GravWidthControllerConfig, PDEEDeltaPoseEnvelopeControllerConfig,
                                        PDEEPoseQuatControllerConfig)
from datagen.config import grav_command_params, safety_config, safety_step_limits

REPO = pathlib.Path(__file__).resolve().parents[2]
_DG_ASSETS = os.environ["DG_ASSETS"]
URDF_PATH = f"{_DG_ASSETS}/enlight_l_grav/enlight_l_grav.urdf"

ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]
# SAPIEN's active-joint order for this URDF (checked in _after_init)
GRIPPER_JOINTS = [
    "left_outer_knuckle_joint",
    "left_inner_knuckle_joint",
    "right_outer_knuckle_joint",
    "right_inner_knuckle_joint",
    "left_inner_finger_joint",
    "right_inner_finger_joint",
]
SOFT_LIMIT = np.array([6.2832, 2.0944, 6.2832, 2.0944, 6.2832, 2.0944, 6.2832])  # joint_limits.yaml soft_*
URDF_LIMIT = np.array([6.3705, 2.1817, 6.3705, 2.1817, 6.3705, 2.1817, 6.3705])
URDF_EFFORT = np.array([100.0, 100.0, 100.0, 100.0, 21.0, 21.0, 21.0])
URDF_VELOCITY = np.array([2.4958, 2.4958, 2.4958, 2.4958, 5.8119, 5.8119, 5.8119])
# Flexiv's initial position (config/Enlight-L/initial_positions.yaml); also the bridge's reference posture.
# Tool pointing down 0.09 m above the table of the cell (base frame (0.401, 0, -0.060)).
HOME_Q = np.array([0.0, -0.69813, 0.0, 1.570796, 0.0, -0.872665, 0.0])
# Start pose of the tasks with tall objects or a drawer: tool pointing down 0.30 m above the table,
# base frame (0.40, 0, 0.15). From HOME_Q, the open fingers (down to 0.087 m above the table) intersect a 115 mm
# cylinder or an open drawer's front panel spawned under them. Obtained by moving the tool straight up from
# HOME_Q with pd_ee_pose; datagen/tests/test_grav.py checks its forward kinematics.
READY_Q = np.array([0.0, -0.42757, 0.0, 1.18572, 0.0, -1.52829, 0.0])
READY_TCP_BASE = np.array([0.40, 0.0, 0.15])
MOUNT_PAIR = ("link7", "grav_base_link")  # rigidly connected through the flange; must not collide
MOUNT_NOCOLLIDE_BIT = 29  # collision group 2


def gripper_qpos(gap: float) -> np.ndarray:
    th = float(grav.theta_from_gap(gap))
    return np.array([grav.LINKAGE_MULTIPLIER[j] * th for j in GRIPPER_JOINTS])


def load_camera_config() -> dict:
    return yaml.safe_load((REPO / "datagen/configs/cameras.yaml").read_text())


@register_agent()
class EnlightLGrav(BaseAgent):
    uid = "enlight_l_grav"
    urdf_path = URDF_PATH
    urdf_config = dict(
        _materials=dict(gripper=dict(static_friction=2.0, dynamic_friction=2.0, restitution=0.0)),
        link=dict(
            left_finger_tip=dict(material="gripper", patch_radius=0.1, min_patch_radius=0.1),
            right_finger_tip=dict(material="gripper", patch_radius=0.1, min_patch_radius=0.1),
        ),
    )
    keyframes = dict(
        rest=Keyframe(qpos=np.concatenate([HOME_Q, gripper_qpos(grav.WIDTH_MAX)]), pose=sapien.Pose()),
        zeros=Keyframe(qpos=np.concatenate([np.zeros(7), gripper_qpos(grav.WIDTH_MAX)]), pose=sapien.Pose()),
        ready=Keyframe(qpos=np.concatenate([READY_Q, gripper_qpos(grav.WIDTH_MAX)]), pose=sapien.Pose()),
    )

    arm_joint_names = ARM_JOINTS
    gripper_joint_names = GRIPPER_JOINTS
    ee_link_name = "grav_tcp"

    # Arm joint drives (PD, gravity of the robot links disabled by ManiSkill's balance_passive_force, which
    # plays the role of an arm controller's gravity compensation). Force limits = URDF efforts.
    # Gains chosen by a sweep of stiffness/damping pairs: with 2000/100 a 5 cm lateral tool step saturates J1 (about 250 N m asked, 100 N m limit) and overshoots
    # 6.4% (the step-response check's limit is 5%); 4000/250 overshoots 1.2%, settles in 0.20 s, and tracks a ramp with a lag of
    # alpha ~ 0.66 per 15 Hz step (lead = v*dt/alpha ~ v * 0.1 s), so commands stay within the SafetyEnvelope's
    # 16.7 mm of the measured pose up to about 0.15 m/s.
    arm_stiffness = 4000.0
    arm_damping = 250.0
    arm_force_limit = URDF_EFFORT
    arm_friction = 0.0
    # Grav: the two outer knuckles are driven (GravWidthController: common target, force mode on contact,
    # 20 N per pad -> about 1.1 N m, below the 5 N m cap); the inner knuckles and inner finger joints are
    # passive, the parallelograms are closed by point constraints (_after_loading_articulation).
    # Stiffness 50 N m/rad: the force-mode lead for 20 N is then ~23 mrad, above one ramp step (~5 mrad at
    # 0.05 m/s), and a common sideways shift of the fingers meets ~30 kN/m. Damping about critical for the
    # outer chain (~8.5e-4 kg m^2 with the linkage masses of make_enlight_assets.py).
    gripper_active_joint_names = ["left_outer_knuckle_joint", "right_outer_knuckle_joint"]
    gripper_passive_joint_names = [
        "left_inner_knuckle_joint",
        "right_inner_knuckle_joint",
        "left_inner_finger_joint",
        "right_inner_finger_joint",
    ]
    gripper_stiffness = 50.0
    gripper_damping = 0.4
    gripper_force_limit = 5.0
    # Parallelogram closure (flexiv_description grav_macro.xacro): the inner knuckle pivot is offset from the
    # outer one by (0, 0.016, 0.017) m in the knuckle frames and both bars are 0.058 m long, so the end of the
    # inner bar coincides with the point (0, 0.016, 0.017) of the finger mount for every knuckle angle.
    LOOP_INNER_BAR_END = [0.0, 0.0, 0.058]
    LOOP_MOUNT_POINT = [0.0, 0.016, 0.017]

    @property
    def _sensor_configs(self):
        c = load_camera_config()
        w = c["wrist"]
        size = c["image_size"]
        pose = sapien_utils.look_at(eye=w["eye"], target=w["look_at"], up=w.get("up", [0, 0, 1]))
        return [
            CameraConfig(
                uid="wrist",
                pose=pose,
                width=size["width"],
                height=size["height"],
                fov=np.deg2rad(w["fovy_deg"]),
                near=w["near"],
                far=w["far"],
                mount=self.robot.links_map["grav_base_link"],
            )
        ]

    @property
    def _controller_configs(self):
        soft = np.stack([-SOFT_LIMIT, SOFT_LIMIT], axis=1)
        arm_pd_joint_pos = PDJointPosControllerConfig(
            self.arm_joint_names,
            lower=-SOFT_LIMIT,
            upper=SOFT_LIMIT,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            friction=self.arm_friction,
            normalize_action=False,
        )
        arm_pd_joint_delta_pos = PDJointPosControllerConfig(
            self.arm_joint_names,
            lower=-0.1,
            upper=0.1,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            friction=self.arm_friction,
            use_delta=True,
        )
        arm_pd_joint_target_delta_pos = deepcopy(arm_pd_joint_delta_pos)
        arm_pd_joint_target_delta_pos.use_target = True
        arm_pd_ee_delta_pose = PDEEPoseControllerConfig(
            joint_names=self.arm_joint_names,
            pos_lower=-0.1,
            pos_upper=0.1,
            rot_lower=-0.1,
            rot_upper=0.1,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            friction=self.arm_friction,
            ee_link=self.ee_link_name,
            urdf_path=self.urdf_path,
        )
        arm_pd_ee_pose = PDEEPoseQuatControllerConfig(
            self.arm_joint_names,
            lower=None,
            upper=None,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            friction=self.arm_friction,
            ee_link=self.ee_link_name,
            urdf_path=self.urdf_path,
            ik_limits=soft,
        )
        # reinforcement-learning mode: tool-pose change relative to the measured pose, bounded at 90% of the
        # bridge's per-command limits and clipped into its workspace box (controllers.py)
        step_t, step_r = safety_step_limits()
        cell = safety_config()
        arm_pd_ee_delta_pose_envelope = PDEEDeltaPoseEnvelopeControllerConfig(
            self.arm_joint_names,
            lower=None,
            upper=None,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            friction=self.arm_friction,
            ee_link=self.ee_link_name,
            urdf_path=self.urdf_path,
            ik_limits=soft,
            pos_norm_max=0.9 * step_t,
            rot_norm_max=0.9 * step_r,
            workspace_min=tuple(cell.workspace_min),
            workspace_max=tuple(cell.workspace_max),
        )
        grav_speed, grav_force = grav_command_params()  # the gripper command speed and force
        gripper = GravWidthControllerConfig(
            self.gripper_active_joint_names,
            lower=None,
            upper=None,
            stiffness=self.gripper_stiffness,
            damping=self.gripper_damping,
            force_limit=self.gripper_force_limit,
            max_speed=grav_speed,
            grip_force=grav_force,
        )
        # the delta modes (RL) take every action element normalised to [-1, 1], as ManiSkill's other robots do:
        # gripper -1 -> 0 m, +1 -> 0.100 m pad gap
        gripper_norm = deepcopy(gripper)
        gripper_norm.normalize_action = True
        gripper_passive = PassiveControllerConfig(joint_names=self.gripper_passive_joint_names, damping=0.0, friction=0.0)
        controller_configs = dict(
            pd_joint_pos=dict(arm=arm_pd_joint_pos, gripper_passive=gripper_passive, gripper=gripper),
            pd_joint_delta_pos=dict(arm=arm_pd_joint_delta_pos, gripper_passive=gripper_passive, gripper=gripper_norm),
            pd_joint_target_delta_pos=dict(arm=arm_pd_joint_target_delta_pos, gripper_passive=gripper_passive, gripper=gripper_norm),
            pd_ee_delta_pose=dict(arm=arm_pd_ee_delta_pose, gripper_passive=gripper_passive, gripper=gripper_norm),
            pd_ee_pose=dict(arm=arm_pd_ee_pose, gripper_passive=gripper_passive, gripper=gripper),
            pd_ee_delta_pose_envelope=dict(arm=arm_pd_ee_delta_pose_envelope, gripper_passive=gripper_passive,
                                           gripper=gripper_norm),
        )
        return deepcopy_dict(controller_configs)

    def reset(self, init_qpos: torch.Tensor = None):
        # BaseEnv.reset() calls this while scene._reset_mask still marks only the environments being reset,
        # but resets the controllers after setting the mask back to all ones; GravWidthController.reset()
        # reads the mask recorded here (see agents/controllers.py).
        self.scene._dg_reset_mask = self.scene._reset_mask.clone()
        super().reset(init_qpos)

    def _after_loading_articulation(self):
        # Close the two Grav parallelograms (as ManiSkill's XArm6Robotiq closes the Robotiq loops): a D6 joint
        # with all three translations locked ties the end of each inner bar to its finger mount.
        self.loop_drives = []
        for side in ("left", "right"):
            bar = self.robot.links_map[f"{side}_inner_bar"]
            mount = self.robot.links_map[f"{side}_finger_mount"]
            d = self.scene.create_drive(bar, sapien.Pose(self.LOOP_INNER_BAR_END), mount, sapien.Pose(self.LOOP_MOUNT_POINT))
            d.set_limit_x(0, 0)
            d.set_limit_y(0, 0)
            d.set_limit_z(0, 0)
            self.loop_drives.append(d)
        # link7 and grav_base_link are bolted together through the flange (fixed joints; the flange has no
        # collision shape), so PhysX's articulation self-collision filter, which excludes parent-child pairs
        # only, keeps the pair: their meshes overlap by 1.37 mm at the mount and the solver spent about 116 N s
        # per physics step on that contact, which it cannot resolve (found by datagen/scripts/check_resets.py).
        # Exclude the pair with a shared bit in collision group 2, ManiSkill's convention for
        # "never collide" (xarm6_robotiq uses bit 31 for its gripper links; the scene builders use 30 and 31).
        for name in MOUNT_PAIR:
            self.robot.links_map[name].set_collision_group_bit(group=2, bit_idx=MOUNT_NOCOLLIDE_BIT, bit=1)

    def _after_init(self):
        names = [j.name for j in self.robot.get_active_joints()]
        assert names == ARM_JOINTS + GRIPPER_JOINTS, names
        self.finger1_link = self.robot.links_map["left_finger_tip"]
        self.finger2_link = self.robot.links_map["right_finger_tip"]
        self.gripper_base = self.robot.links_map["grav_base_link"]
        self.tcp = self.robot.links_map[self.ee_link_name]
        self.base_link = self.robot.links_map["base_link"]

    # ------------------------------------------------------------------ state in the bridge's conventions
    @property
    def tcp_pose(self) -> Pose:
        """Tool (grav_tcp) pose in the world frame (ManiSkill convention, e.g. for rewards)."""
        return self.tcp.pose

    @property
    def tcp_pose_base(self) -> Pose:
        """Tool (grav_tcp) pose in the robot base frame."""
        return self.base_link.pose.inv() * self.tcp.pose

    def tcp_pose7_base(self) -> torch.Tensor:
        """(N, 7) [x, y, z, qw, qx, qy, qz] in the base frame, qw >= 0 (bridge canonical_quat)."""
        p = self.tcp_pose_base.raw_pose.clone()
        flip = p[:, 3:4] < 0
        p[:, 3:] = torch.where(flip, -p[:, 3:], p[:, 3:])
        return p

    @property
    def arm_qpos(self) -> torch.Tensor:
        return self.robot.get_qpos()[:, :7]

    @property
    def arm_qvel(self) -> torch.Tensor:
        return self.robot.get_qvel()[:, :7]

    @property
    def gripper_width(self) -> torch.Tensor:
        """Measured pad gap (m): distance between the two pad faces along the gripper's closing axis."""
        y_g = self.gripper_base.pose.to_transformation_matrix()[:, :3, 1]
        d = self.finger2_link.pose.p - self.finger1_link.pose.p
        return (d * y_g).sum(-1) - 2.0 * grav.PAD_FACE_Y

    def is_grasping(self, object: Actor, min_force=0.5, max_angle=85):
        """Same test as ManiSkill's Panda / XArm6Robotiq is_grasping: the contact force ON each finger tip
        (get_pairwise_contact_forces(tip, object) is the force on the tip) is at least min_force and within
        max_angle of that finger's OPENING direction. On the Grav both pad faces are at +y of their own tip
        frame, facing the centre (left tip on the gripper's -y side, right tip rotated by pi about z), so the
        opening direction is -y of each tip frame."""
        l_contact_forces = self.scene.get_pairwise_contact_forces(self.finger1_link, object)
        r_contact_forces = self.scene.get_pairwise_contact_forces(self.finger2_link, object)
        lforce = torch.linalg.norm(l_contact_forces, axis=1)
        rforce = torch.linalg.norm(r_contact_forces, axis=1)
        ldirection = -self.finger1_link.pose.to_transformation_matrix()[..., :3, 1]
        rdirection = -self.finger2_link.pose.to_transformation_matrix()[..., :3, 1]
        langle = common.compute_angle_between(ldirection, l_contact_forces)
        rangle = common.compute_angle_between(rdirection, r_contact_forces)
        lflag = torch.logical_and(lforce >= min_force, torch.rad2deg(langle) <= max_angle)
        rflag = torch.logical_and(rforce >= min_force, torch.rad2deg(rangle) <= max_angle)
        return torch.logical_and(lflag, rflag)

    def is_static(self, threshold: float = 0.2):
        return torch.max(torch.abs(self.arm_qvel), 1)[0] <= threshold
