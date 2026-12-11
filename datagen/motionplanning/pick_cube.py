"""Motion-planning solution of EnlightPickCube-v1.

The steps of ManiSkill 3.0.1's (commit 62ff3a5) mani_skill/examples/motionplanning/panda/solutions/pick_cube.py: grasp from the
cube's oriented bounding box (compute_grasp_info_by_obb, approaching straight down, closing axis chosen near
the tool's current y axis), reach 5 cm above the grasp, descend with a screw motion, close, move to the goal
with a screw motion. Differences:
  - the grasp centre is the cube centre, raised if needed so that the tool stays 2 mm above the lowest tool
    height of the cell's SafetyEnvelope (workspace_min z, bridge/configs/safety_cell.yaml);
  - the opening is pre-shaped to the cube width + 20 mm on the way to the reach pose (the Grav moves at the
    bridge's 0.05 m/s; closing from fully open takes 18 steps);
  - a planning failure at any step ends the attempt (upstream continues with the next call);
  - the final move holds its last target for SETTLE_STEPS more steps (refine_steps), because the simulated
    arm lags its target by about 1.5 control steps (robot check d) and success needs the robot to be static.
"""

from __future__ import annotations

import numpy as np
import sapien

from mani_skill.examples.motionplanning.base_motionplanner.utils import compute_grasp_info_by_obb, get_actor_obb

from datagen import config as C
from datagen.motionplanning.enlight_solver import EnlightMotionPlanningSolver, build_grasp_pose

FINGER_LENGTH = 0.025  # upstream's depth argument; only moves the OBB centre along the approach, unused below
SETTLE_STEPS = 5
TOOL_Z_MARGIN = 0.002


def tool_z_min_world(env) -> float:
    return float(C.safety_config().workspace_min[2] + C.enlight_base_world()[2])


def solve(env, seed=None, debug=False, vis=False):
    env.reset(seed=seed)
    u = env.unwrapped
    planner = EnlightMotionPlanningSolver(env, debug=debug, vis=vis, base_pose=u.agent.robot.pose)
    obb = get_actor_obb(u.cube)
    approaching = np.array([0, 0, -1])
    target_closing = u.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()
    info = compute_grasp_info_by_obb(obb, approaching=approaching, target_closing=target_closing, depth=FINGER_LENGTH)
    closing = info["closing"]
    width = float(info["extents"][1])
    center = u.cube.pose.sp.p.copy()
    center[2] = max(center[2], tool_z_min_world(env) + TOOL_Z_MARGIN)
    grasp_pose = build_grasp_pose(approaching, closing, center)

    planner.set_gripper(width + 0.02)
    reach_pose = grasp_pose * sapien.Pose([0, 0, -0.05])
    stages = [("reach", reach_pose, 0), ("grasp", grasp_pose, 0)]
    for name, pose, refine in stages:
        res = planner.move_to_pose_with_screw(pose, refine_steps=refine)
        if res == -1:
            planner.close()
            return -1, name
    planner.close_gripper()
    goal_pose = sapien.Pose(u.goal_site.pose.sp.p, grasp_pose.q)
    res = planner.move_to_pose_with_screw(goal_pose, refine_steps=SETTLE_STEPS)
    planner.close()
    if res == -1:
        return -1, "goal"
    return res, "done"
