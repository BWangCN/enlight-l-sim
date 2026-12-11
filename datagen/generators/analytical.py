"""Analytical generator: scripted way-points from the simulator's ground-truth poses, solved
by inverse kinematics and motion planning (straight tool lines; mplib's RRTConnect as fallback), executed in
pd_joint_pos at CONTROL_HZ.

Every segment's joint path is re-timed in the tool's own path length (datagen/generators/common.py: at most
the episode's tool speed, at most W_CMD_MAX in rotation, trapezoidal), so that the bridge's SafetyEnvelope
would not clip any command; every recorded step is checked with it afterwards (datagen/scripts/gen_analytical.py).

Way-points (datagen/motionplanning/task_poses.py) and the per-episode variation, drawn from the reset seed:
  EnlightPutInBowl-v1. Grasp from the object's oriented bounding box (top-down, closing across a horizontal box
    axis), searched over the four 90-degree turns about the tool axis: the turn closest to the current tool
    yaw first, a 90-degree turn only if the other box extent fits the gripper; the first candidate whose
    way-points all have collision-free IK is used. Grasp yaw jitter +-4 deg.
    approach to approach_h (4-8 cm) above the grasp, pre-shaping the gripper to the object width + 2 cm ->
    descend (speed x slow) -> close (force mode) -> lift straight up to the transport height (the object's
    lowest point release_clear = 2-4 cm above the bowl's rim, plus transport_extra = 0.5-2 cm; speed x slow)
    -> transport over the bowl's centre (+-8 mm) -> lower by transport_extra (speed x slow) -> open to width +
    3 cm -> retreat 4-8 cm up (at least 5 cm above the object's highest possible point) -> hold still until
    success.
  EnlightCloseDrawer-v1. Tool pointing down, x axis along the drawer's outward axis, gripper closed.
    approach to above_h (4-8 cm) above the push point -> descend to the push point (1 cm in front of the
    handle; height +-3 mm; speed x slow) -> push along the drawer axis until the drawer is end_open = 1-5 mm
    from closed (speed v_push) -> back off 0-15 mm (none below 2 mm) -> hold still until success.
  Speeds: v = 0.75-1.0 x V_CMD_MAX, slow = 0.6-0.9 (bowl) / 0.7-1.0 (drawer), v_push = 0.7-1.0 x V_CMD_MAX.

Failure classes (the first that applies; the episode is dropped):
  no_ik             no grasp candidate (bowl) or way-point (drawer) has a collision-free IK solution;
  planning_failed   the straight line and RRTConnect both failed for a segment;
  slip              the object is not held after closing, after the lift or after the transport;
  missed_placement  bowl: released, but the object is not in the bowl at the end; drawer: pushed, but the
                    drawer is not closed at the end;
  time_out          the episode limit was reached otherwise;
  limit_violation   the episode reached success, but a command would be clipped by the SafetyEnvelope or a
                    joint left the bridge's soft limits.
"""

from __future__ import annotations

import numpy as np
import sapien
from transforms3d.euler import euler2quat
from transforms3d.quaternions import mat2quat, qmult

from datagen.generators.common import V_CMD_MAX, W_CMD_MAX, Kinematics, quat_angle, retime, slerp
from datagen.motionplanning import task_poses as TP

NO_IK, PLAN, SLIP, MISSED, TIMEOUT, LIMITS = "no_ik", "planning_failed", "slip", "missed_placement", "time_out", "limit_violation"
FAILURE_CLASSES = (NO_IK, PLAN, SLIP, MISSED, TIMEOUT, LIMITS)
PLAN_TIME_STEP = 0.01  # s, dense path from mplib's RRTConnect (fallback); re-timed afterwards
LINE_STEP = 0.002  # m, straight-line way-point spacing (position)
LINE_ROT_STEP = 0.02  # rad, straight-line way-point spacing (orientation)
MAX_JOINT_JUMP = 0.1  # rad between two straight-line way-points: larger means the IK changed branch
PHASES = {"start": 0, "approach": 1, "descend": 2, "close": 3, "lift": 4, "transport": 5, "lower": 6, "release": 7,
          "retreat": 8, "hold": 9, "push": 10, "back_off": 11}
MAX_GRASP_WIDTH = 0.085  # a box extent the gripper may close across (pre-shape = width + 2 cm <= 0.105 -> 0.100)
RELEASE_MARGIN = 0.03  # open to the grasp width + 3 cm
ATTACH_SHRINK = 0.004  # the held object's box, shrunk along the closing axis so that the pads do not count as collisions


class EpisodeEnd(Exception):
    def __init__(self, cls: str | None, detail: str = ""):
        super().__init__(f"{cls}: {detail}")
        self.cls = cls
        self.detail = detail


class Runner:
    """Steps the (recorded) environment with pd_joint_pos commands; logs, per step, the commanded tool pose
    (forward kinematics of the commanded joint target, base frame), the phase, and for the limit checks the
    tool pose measured when the command is sent."""

    def __init__(self, env, chk: TP.IKChecker, kin: Kinematics):
        self.env = env
        self.u = env.unwrapped
        self.chk = chk
        self.planner = chk.planner
        self.kin = kin
        self.dt = 1.0 / self.u.control_freq
        self.max_steps = int(env.get_wrapper_attr("_max_episode_steps"))  # ManiSkill TimeLimitWrapper
        self.q_cmd = self.u.agent.arm_qpos[0].cpu().numpy().astype(float)
        self.gap_cmd = float(self.u.agent.gripper_width[0])
        self.phase = PHASES["start"]
        self.steps = 0
        self.info = None
        self.meas, self.cmd_tcp, self.cmd_gap, self.q_target, self.q_meas = [], [], [], [], []
        self.flags: dict = {}
        self.params: dict = {}
        self.planner.planning_world.set_use_attach(False)  # mplib keeps the last plan's setting

    # -------------------------------------------------------------------------------------------- stepping
    def step(self, q7: np.ndarray, gap: float) -> dict:
        q7 = np.asarray(q7, dtype=float)
        meas = self.u.agent.tcp_pose7_base()[0].cpu().numpy().astype(float)
        cmd = self.kin.tcp_base(q7)
        self.q_meas.append(self.u.agent.arm_qpos[0].cpu().numpy().astype(float))
        _, _, _, trunc, info = self.env.step(np.concatenate([q7, [gap]]).astype(np.float32))
        self.env.add_step_extras(cmd_tcp_pose=cmd.astype(np.float32), phase=np.int16(self.phase))
        self.meas.append(meas)
        self.cmd_tcp.append(cmd)
        self.cmd_gap.append(gap)
        self.q_target.append(q7)
        self.q_cmd, self.gap_cmd, self.info = q7, gap, info
        self.steps += 1
        if self.steps >= self.max_steps or bool(np.asarray(trunc).any()):
            raise EpisodeEnd(None, "step limit")
        return info

    def follow(self, targets: np.ndarray, gap: float | None = None) -> None:
        for q in targets:
            self.step(q, self.gap_cmd if gap is None else gap)

    def hold(self, n: int, gap: float | None = None) -> None:
        for _ in range(n):
            self.step(self.q_cmd, self.gap_cmd if gap is None else gap)

    def gripper_to(self, gap: float, max_steps: int = 25, min_steps: int = 3) -> None:
        """Command the pad gap and hold the arm until the measured gap reaches it or stops moving (force mode
        on contact)."""
        prev = float(self.u.agent.gripper_width[0])
        still = 0
        for i in range(max_steps):
            self.step(self.q_cmd, gap)
            g = float(self.u.agent.gripper_width[0])
            still = still + 1 if abs(g - prev) < 2e-4 else 0
            prev = g
            if i + 1 >= min_steps and (abs(g - gap) < 5e-4 or still >= 2):
                return

    def success(self) -> bool:
        return self.info is not None and bool(self.info["success"][0])

    def hold_until_success(self) -> None:
        self.phase = PHASES["hold"]
        while not self.success():
            self.hold(1)

    # -------------------------------------------------------------------------------------------- planning
    def q_full(self, gap: float | None = None, q7: np.ndarray | None = None) -> np.ndarray:
        q = TP.robot_qpos_with_gap(self.env, self.gap_cmd if gap is None else gap)
        q[:7] = self.q_cmd if q7 is None else q7
        return q

    def ik(self, pose: sapien.Pose, gap: float, q7: np.ndarray | None = None):
        return self.chk.ik(pose, self.q_full(gap, q7))

    def line_path(self, pose: sapien.Pose, gap: float | None, use_attach: bool) -> np.ndarray | None:
        """Joint path along the straight line from the commanded tool pose to `pose` (position linear, orientation
        by slerp, way-points LINE_STEP / LINE_ROT_STEP apart), each way-point solved from the previous one, inside
        the planning URDF's limits and collision-free in the planning world (with the held object if
        use_attach). None if any way-point fails. (mplib's plan_screw takes 0.1 rad Jacobian steps and fits a
        spline through them, which leaves the line by millimetres.)"""
        goal = np.asarray(self.planner.transform_goal_to_wrt_base(np.concatenate([pose.p, pose.q])), dtype=float)
        start = self.kin.tcp_base(self.q_cmd)
        n = int(max(1, np.ceil(np.linalg.norm(goal[:3] - start[:3]) / LINE_STEP),
                    np.ceil(quat_angle(start[3:], goal[3:]) / LINE_ROT_STEP)))
        lo, hi = self.kin.arm_limits()
        pw = self.planner.planning_world
        pw.set_use_attach(use_attach)
        self.planner.robot.set_qpos(self.q_full(gap), True)
        q, qs = self.q_cmd.copy(), [self.q_cmd.copy()]
        for i in range(1, n + 1):
            s = i / n
            tgt = np.concatenate([start[:3] + s * (goal[:3] - start[:3]), slerp(start[3:], goal[3:], s)])
            qn = self.kin.ik_near(tgt, q)
            if qn is None or np.abs(qn - q).max() > MAX_JOINT_JUMP or np.any(qn < lo) or np.any(qn > hi):
                return None
            pw.set_qpos_all(qn)
            if len(pw.collide_full()):
                return None
            qs.append(qn)
            q = qn
        return np.array(qs)

    def plan(self, pose: sapien.Pose, v: float, gap: float | None = None, use_attach: bool = False) -> np.ndarray:
        """Straight line if possible, else RRTConnect (mplib, the upstream solvers' fallback); re-timed."""
        path = self.line_path(pose, gap, use_attach)
        if path is None:
            goal = np.concatenate([pose.p, pose.q])
            res = self.planner.plan_qpos_to_pose(goal, self.q_full(gap), time_step=PLAN_TIME_STEP, use_attach=use_attach,
                                                 wrt_world=True, planning_time=2.0)
            self.flags["rrt_segments"] = self.flags.get("rrt_segments", 0) + 1
            self.flags.setdefault("rrt_phases", []).append(self.phase)
            if res["status"] != "Success":
                raise EpisodeEnd(PLAN, f"phase {self.phase}: {res['status']}")
            path = np.vstack([self.q_cmd[None], np.asarray(res["position"])[:, :7]])
        return retime(self.kin, path, self.dt, v, W_CMD_MAX)

    def move(self, phase: str, pose: sapien.Pose, v: float, gap: float | None = None, use_attach: bool = False) -> None:
        self.phase = PHASES[phase]
        self.follow(self.plan(pose, v, gap=gap, use_attach=use_attach), gap)


def _yawed(pose: sapien.Pose, yaw: float) -> sapien.Pose:
    """The pose turned by `yaw` about its own z axis (the tool axis)."""
    return sapien.Pose(pose.p, qmult(pose.q, euler2quat(0, 0, yaw)))


def _at(pose: sapien.Pose, p) -> sapien.Pose:
    return sapien.Pose(np.asarray(p, dtype=float), pose.q)


def _tool_yaw(q: np.ndarray) -> float:
    """Yaw of the tool's closing (y) axis in the world frame, for a tool pointing down."""
    T = sapien.Pose(q=q).to_transformation_matrix()
    return float(np.arctan2(T[1, 1], T[0, 1]))


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


# ================================================================================================ bowl task
def grasp_candidates(env, rng: np.random.Generator) -> list[dict]:
    """Top-down grasps of the object's oriented bounding box, turned by 0, 90, 180, 270 deg about the tool axis
    and ordered by the yaw change from the current tool orientation; a turn by 90 deg closes across the other
    horizontal box extent and is kept only if that extent fits the gripper. Each candidate carries the same
    random yaw jitter (+-4 deg)."""
    u = env.unwrapped
    P = TP.bowl_task_poses(env)
    g0 = P["grasp"]
    obb_extents = np.asarray(TP.bowl_task_objects(env)["object"][1], dtype=float)
    obj_R = np.asarray(TP.bowl_task_objects(env)["object"][2], dtype=float)[:3, :3]
    tcp_yaw = _tool_yaw(u.agent.tcp.pose.q[0].cpu().numpy())
    jitter = float(np.deg2rad(rng.uniform(-4, 4)))
    out = []
    for k in range(4):
        pose = _yawed(g0, k * np.pi / 2)
        closing = pose.to_transformation_matrix()[:3, 1]
        width = float(np.max(np.abs(obj_R.T @ closing) * obb_extents)) if k % 2 else P["width"]
        if k % 2 and width > MAX_GRASP_WIDTH:
            continue
        pose = _yawed(pose, jitter)
        d = abs(_wrap(_tool_yaw(pose.q) - tcp_yaw))
        out.append(dict(k=k, pose=pose, width=width, preshape=float(min(width + TP.PRESHAPE_MARGIN, 0.100)), yaw_change=d))
    return sorted(out, key=lambda c: c["yaw_change"])


def solve_bowl(r: Runner, rng: np.random.Generator) -> None:
    env, u = r.env, r.u
    prm = dict(v=float(rng.uniform(0.75, 1.0) * V_CMD_MAX), slow=float(rng.uniform(0.6, 0.9)),
               approach_h=float(rng.uniform(0.04, 0.08)), release_clear=float(rng.uniform(0.02, 0.04)),
               transport_extra=float(rng.uniform(0.005, 0.02)), bowl_jitter=rng.uniform(-0.008, 0.008, 2).tolist(),
               retreat_h=float(rng.uniform(0.04, 0.08)))
    v, vs = prm["v"], prm["v"] * prm["slow"]
    P = TP.bowl_task_poses(env)
    objs = TP.bowl_task_objects(env)
    bp = u.bowl.pose.p[0].cpu().numpy().astype(float)
    rim_z = float(bp[2] - u.bowl_rest_z + u.bowl_height)
    release_z = rim_z + prm["release_clear"] + P["below"]
    transport_z = release_z + prm["transport_extra"]
    over_xy = bp[:2] + np.asarray(prm["bowl_jitter"])
    r.chk.set_objects(objs)
    chosen = None
    for c in grasp_candidates(env, rng):
        g = c["pose"]
        ways = (("pre_grasp", _at(g, [g.p[0], g.p[1], g.p[2] + prm["approach_h"]]), c["preshape"]),
                ("grasp", g, c["preshape"]),
                ("lifted", _at(g, [g.p[0], g.p[1], transport_z]), c["width"]),
                ("over_bowl", _at(g, [over_xy[0], over_xy[1], transport_z]), c["width"]),
                ("release", _at(g, [over_xy[0], over_xy[1], release_z]), c["width"]))
        if all(r.ik(pose, gap)[0] for _, pose, gap in ways):
            chosen = (c, {name: pose for name, pose, _ in ways})
            break
    if chosen is None:
        raise EpisodeEnd(NO_IK, "no grasp candidate")
    c, W = chosen
    width, preshape = c["width"], c["preshape"]
    r.params = dict(prm, grasp_turn_deg=90 * c["k"], width=width, preshape=preshape)
    r.move("approach", W["pre_grasp"], v, gap=preshape)
    r.move("descend", W["grasp"], vs, gap=preshape)
    r.hold(1)
    r.phase = PHASES["close"]
    r.gripper_to(0.0, max_steps=20)
    if not bool(r.info["is_grasped"][0]):
        raise EpisodeEnd(SLIP, "not grasped after closing")
    # the object moves with the hand: its box goes from the world to the tool (planning only)
    size = np.asarray(objs["object"][1], dtype=float).copy()
    T_obj = np.asarray(objs["object"][2], dtype=float)
    T_tcp = u.agent.tcp_pose.to_transformation_matrix()[0].cpu().numpy().astype(float)
    rel = np.linalg.inv(T_tcp) @ T_obj
    size -= ATTACH_SHRINK * np.abs(rel[:3, :3].T @ np.array([0.0, 1.0, 0.0]))  # along the closing axis
    r.planner.update_attached_box(size, np.concatenate([rel[:3, 3], mat2quat(rel[:3, :3])]))
    r.chk.set_objects({"bowl": objs["bowl"]})
    r.move("lift", W["lifted"], vs, gap=0.0, use_attach=True)
    if not bool(r.info["is_grasped"][0]):
        raise EpisodeEnd(SLIP, "dropped during the lift")
    r.move("transport", W["over_bowl"], v, gap=0.0, use_attach=True)
    r.move("lower", W["release"], vs, gap=0.0, use_attach=True)
    if not bool(r.info["is_grasped"][0]):
        raise EpisodeEnd(SLIP, "dropped during the transport")
    r.phase = PHASES["release"]
    r.flags["released"] = True
    r.gripper_to(min(width + RELEASE_MARGIN, 0.100), max_steps=20)
    top = float(u.obj.pose.p[0, 2] + u.obj_reach[0])  # upper bound of the object's highest point (world)
    retreat_z = max(W["release"].p[2] + prm["retreat_h"], top + 0.05)
    r.move("retreat", _at(W["release"], [over_xy[0], over_xy[1], retreat_z]), v)
    r.hold_until_success()


# ================================================================================================ drawer task
def solve_drawer(r: Runner, rng: np.random.Generator) -> None:
    env, u = r.env, r.u
    P = TP.drawer_task_poses(env)
    push = P["push_dir"]
    q0 = P["opening"]
    prm = dict(v=float(rng.uniform(0.75, 1.0) * V_CMD_MAX), v_push=float(rng.uniform(0.7, 1.0) * V_CMD_MAX),
               slow=float(rng.uniform(0.7, 1.0)), above_h=float(rng.uniform(0.04, 0.08)),
               push_dz=float(rng.uniform(-0.003, 0.003)), end_open=float(rng.uniform(0.001, 0.005)),
               back_off=float(rng.uniform(0.0, 0.015)))
    pre = _at(P["pre_push"], P["pre_push"].p + np.array([0, 0, prm["push_dz"]]))
    above = _at(pre, pre.p + np.array([0, 0, prm["above_h"]]))
    end_p = u.push_tcp_pos(clearance=0.0)[0].cpu().numpy().astype(float) + (q0 - prm["end_open"]) * push
    end = _at(pre, end_p + np.array([0, 0, prm["push_dz"]]))
    back = _at(end, end.p - prm["back_off"] * push)
    r.chk.set_objects({f"drawer{k}": ("box", *b) for k, b in enumerate(TP.drawer_boxes(env))})
    for name, pose in (("above_front", above), ("pre_push", pre)):
        if not r.ik(pose, 0.0)[0]:
            raise EpisodeEnd(NO_IK, name)
    r.params = dict(prm, opening0=q0)
    r.move("approach", above, prm["v"], gap=0.0)
    r.move("descend", pre, prm["v"] * prm["slow"], gap=0.0)
    # the drawer moves away while it is pushed: plan the push against the drawer at its end position, with the
    # handle face TP.PUSH_END_GAP + 1 mm beyond the finger tips (an exact touch counts as a collision)
    plan_open = prm["end_open"] - TP.PUSH_END_GAP - 0.001
    r.chk.set_objects({f"drawer{k}": ("box", *b) for k, b in enumerate(TP.drawer_boxes(env, opening=plan_open))})
    if not r.ik(end, 0.0)[0]:
        raise EpisodeEnd(NO_IK, "push_end")
    r.flags["pushed"] = True
    r.move("push", end, prm["v_push"], gap=0.0)
    if prm["back_off"] > 0.002:
        r.move("back_off", back, prm["v_push"], gap=0.0)
    r.hold_until_success()


SOLVERS = {"EnlightPutInBowl-v1": solve_bowl, "EnlightCloseDrawer-v1": solve_drawer}


def classify_end(r: Runner, env_id: str) -> str:
    """Failure class when the step limit was reached without success."""
    info = r.info
    if env_id == "EnlightPutInBowl-v1":
        if r.flags.get("released") and not bool(info["obj_in_bowl"][0]):
            return MISSED
        return TIMEOUT
    if r.flags.get("pushed") and not bool(info["drawer_closed"][0]):
        return MISSED
    return TIMEOUT
