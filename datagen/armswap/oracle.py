"""Oracle policy of the arm-swap task: the scripted reference of the closed-loop runs (also check_grasp_hold.py).

A scripted policy that knows the true object poses and speaks the DROID models' action format: 7 Franka joint
actions (joint velocity in [-1, 1], DROID's delta = 0.2 v rad per step; or absolute joint targets) and a gripper
position (0 open .. 1 closed, binary as openpi's DROID client sends it). Like a model behind the runner, it is asked
for a chunk every REPLAN_EVERY steps, from the joint angles it is given (the simulated Franka's in condition A, the
bridge's virtual Franka's in condition B), and the runner executes the chunk open loop.

Plan. Way-points of the canonical tool point (the grasp centre, Franka flange axes; alignment profile table_pad,
T_gc_tcp = identity) in the virtual Franka's base frame, from the simulator's ground truth (task_poses.py, the poses
the analytical generator uses):
  bowl    pre-grasp (8 cm above) -> grasp (top-down, from the object's oriented bounding box; the tool point at the
          box centre, at most MAX_BELOW_TOP below the object's top) -> close -> lift to the
          carrying height -> above the bowl (object's lowest point 3 cm above the rim) -> open -> retreat 8 cm up ->
          hold;
  drawer  close the fingers -> 8 cm above the push start -> push start (1 cm in front of the handle) -> push end
          (drawer 5 mm from closed) -> hold;
  hold    (check_grasp_hold.py) pre-grasp -> grasp -> close -> lift 0.15 m -> hold 2 s -> move 0.15 m sideways -> settle 1 s.
Grasp closing axis and drawer push yaw: of the two equivalent yaws, the one closer to the start pose's tool y axis
(as the generator, expert.py). Targets are recomputed from the true scene at every request until the gripper closes
on the object (bowl, hold) or the push starts (drawer).

Chunk. From the tool pose T0 = FK(q) of the joint angles it is given, the plan moves straight towards the current
way-point at the way-point's speed (position linear, rotation along the geodesic); every planned pose is solved by
the Franka IK seeded with the previous solution (bridge/adapters/franka.py, DLS with DROID's joint limits). A phase
ends when T0 is within its tolerance of the way-point; a dwell phase (gripper, hold) ends after its dwell, the
arm held at the previous way-point; after PHASE_TIMEOUT steps a phase ends anyway (counted).

Commands, both forms, built for the DROID robot: each command inverts DROID's response model, the model the simulated
Franka of condition A uses (armswap_droid_response.yaml: dq = a dq_prev + b s(d; w) + c, with d = 0.2 v for a
joint-velocity action and d = target - measured joints for a joint-position action), so that the predicted joints
follow the plan's next joint target (+ I). The prediction (joints and the last step's motion) runs through the chunk;
its last motion carries over to the next request, where the joints are replaced by the ones given.
  velocity form: v = d / 0.2, clipped as DROID clips (scaled to max |v| <= 1);
  position form: absolute target = predicted joints + d (the target the DROID robot is sent).
I integrates the residual to the way-point, I <- clip(I + KI (q_wp - q), +-I_MAX) per request while the joints given
are within I_STEPS plan steps of it; reset when the way-point changes (contacts, a grasped object's weight).
Why a model of DROID's response: on it a joint does not move under commands inside the dead band (w = 11-24 mrad per
step) and creeps under a zero command (c / (1 - a), up to 2 mrad per step on J2), so a robot following it rests
w + c/b short of an absolute target and holding still takes a persistent command.
Through the bridge (condition B) the same commands meet the virtual Franka's update (franka_response; for joint
targets the absolute-target form q_v <- q_v + gain (target - q_v)), which has no dead band and no creep: there the
holding command moves the virtual Franka. That is part of what condition B measures.
"""

from __future__ import annotations

import numpy as np

REPLAN_EVERY = 8  # steps per request, as the runner
CONTROL_HZ = 15.0
SPEED = 0.10  # m/s, free motion of the tool point
FINE_SPEED = 0.05  # m/s, the last 8 cm to a grasp, the push
ROT_SPEED = 0.8  # rad/s
TOL = 0.010  # m, way-points in free space
FINE_TOL = 0.004  # m, grasp and push
ROT_TOL = np.radians(4.0)
GRIP_DWELL = 16  # steps for the Robotiq to close or open (about 11 steps full stroke) plus settling
PHASE_TIMEOUT = 150  # steps
KI = 0.2  # per request, within I_STEPS plan steps of the way-point
I_STEPS = 3  # plan steps (20 mm at SPEED, 10 mm at FINE_SPEED)
I_MAX = 0.10  # rad
DOWN = np.array([0.0, 0.0, -1.0])
LIFT_HOLD = 0.15  # m, script "hold"
SIDEWAYS = 0.15  # m, script "hold"
SIDEWAYS_SPEED = 0.15  # m/s, script "hold"
HOLD_STEPS = 30  # 2 s, script "hold"
SETTLE_STEPS = 15  # 1 s, script "hold"
CARRY_CLEAR = 0.03  # m, lift: object's lowest point above the rim height before moving over the bowl
# m: the Robotiq 2F-85's inner knuckles reach about 35 mm above the open pads' centre, which is 12 mm above the tool
# point; grasping the 101 mm soup can at its centre puts them on the can's top. The tool
# point stays at most this far below the object's top (only the can is affected among the bowl task's objects).
MAX_BELOW_TOP = 0.040


def _rot_angle(R1: np.ndarray, R2: np.ndarray) -> float:
    c = (np.trace(R1.T @ R2) - 1.0) / 2.0
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def _slerp_R(R0: np.ndarray, R1: np.ndarray, s: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation, Slerp

    return Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([R0, R1])))([s]).as_matrix()[0]


def tool_chain():
    """Franka chain to the canonical tool point (grasp centre) of the table_pad alignment."""
    from bridge.adapters.franka import panda_tool_chain

    from datagen.armswap import cell

    al = cell.alignment()
    return panda_tool_chain(al.T_link8_gc @ al.T_gc_tcp)


def pose(p, R) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


class Phase:
    def __init__(self, name: str, T: np.ndarray, grip: float, tol: float = TOL, speed: float = SPEED, dwell: int = 0,
                 hold: bool = False):
        self.name, self.T, self.grip, self.tol, self.speed, self.dwell, self.hold = name, T, grip, tol, speed, dwell, hold


# ------------------------------------------------------------------------------------------------ scene targets
def start_closing_world() -> np.ndarray:
    """The start pose's tool y axis (world; the Franka frame has the world's axes)."""
    from datagen.armswap import cell

    return np.asarray(cell.start_tcp_F(), dtype=float)[:3, 1]


def grasp_target(u, i: int = 0) -> dict:
    """Top-down grasp of the object (world frame), closing axis closer to the start pose's tool y axis; the tool point
    at the bounding box's centre, but at most MAX_BELOW_TOP below the object's top (Robotiq 2F-85: see there)."""
    from mani_skill.examples.motionplanning.base_motionplanner.utils import get_actor_obb

    from datagen.motionplanning import task_poses as TP

    g = TP.object_grasp(u, i, target_closing=start_closing_world())
    T = g["pose"].to_transformation_matrix()
    top = float(np.asarray(get_actor_obb(u._objs[i]).vertices)[:, 2].max())
    below = g["below"]
    if T[2, 3] < top - MAX_BELOW_TOP:
        below += top - MAX_BELOW_TOP - T[2, 3]  # the tool point moves up: the object reaches further below it
        T[2, 3] = top - MAX_BELOW_TOP
    return dict(T=T, below=below, width=g["width"])


def bowl_rim_z(u, i: int = 0) -> tuple[np.ndarray, float]:
    bp = u.bowl.pose.p[i].cpu().numpy().astype(float)
    return bp, float(bp[2] - u.bowl_rest_z + u.bowl_height)


def drawer_targets(u, i: int = 0) -> dict:
    from datagen.motionplanning import task_poses as TP

    d = TP.drawer_task_poses(u, i)
    out = {k: d[k].to_transformation_matrix() for k in ("above_front", "pre_push", "push_end")}
    y = start_closing_world()
    for k, T in out.items():
        if float(np.dot(T[:3, 1], y)) < 0.0:  # the other of the two equivalent yaws (rotation by pi about tool z)
            T = T.copy()
            T[:3, 0] *= -1.0
            T[:3, 1] *= -1.0
            out[k] = T
    return out


class Oracle:
    """See the module docstring. `env` is the task env whose true scene the oracle reads (unwrapped ManiSkill env of
    either robot); `form` is "velocity" or "position"; `script` is "bowl", "drawer" or "hold"."""

    def __init__(self, env, form: str, script: str):
        from datagen.armswap import cell
        from datagen.armswap.franka_robotiq import response_params

        assert form in ("velocity", "position") and script in ("bowl", "drawer", "hold")
        self.u = env.unwrapped if hasattr(env, "unwrapped") else env
        self.form, self.script = form, script
        self.chain = tool_chain()
        self.base = cell.franka_base_world()
        self.k = 0
        self.steps_in_phase = 0
        self.I = np.zeros(7)
        self.frozen = False
        self._dq_pred = np.zeros(7)
        p = response_params()
        m = p[p["model"]]
        self.droid = tuple(np.asarray(m.get(k, [0.0] * 7), float) for k in ("a", "b", "c", "w")) + (
            np.asarray(p["qd_max"], float) / CONTROL_HZ,)
        self.log: list[dict] = []
        self.timeouts: list[str] = []
        self.phases = self._phases()

    # ------------------------------------------------------------------ way-points
    def _F(self, T_world: np.ndarray) -> np.ndarray:
        T = T_world.copy()
        T[:3, 3] = T[:3, 3] - self.base
        return T

    def _phases(self) -> list[Phase]:
        u = self.u
        if self.script in ("bowl", "hold"):
            g = grasp_target(u)
            Tg = self._F(g["T"])
            Tpre = Tg.copy()
            Tpre[2, 3] += 0.08
            ph = [Phase("pre_grasp", Tpre, 0.0), Phase("grasp", Tg, 0.0, tol=FINE_TOL, speed=FINE_SPEED),
                  Phase("close", Tg, 1.0, tol=FINE_TOL, speed=FINE_SPEED, dwell=GRIP_DWELL)]
            if self.script == "hold":
                Tl = Tg.copy()
                Tl[2, 3] += LIFT_HOLD
                Ts = Tl.copy()
                y_world = Ts[1, 3] + self.base[1]
                Ts[1, 3] += (-1.0 if y_world > 0.0 else 1.0) * SIDEWAYS  # towards (and past) the cell's centre line
                ph += [Phase("lift", Tl, 1.0), Phase("hold", Tl, 1.0, dwell=HOLD_STEPS),
                       Phase("sideways", Ts, 1.0, speed=SIDEWAYS_SPEED), Phase("settle", Ts, 1.0, dwell=SETTLE_STEPS, hold=True)]
                return ph
            bp, rim = bowl_rim_z(u)
            z_carry = rim + CARRY_CLEAR + g["below"]
            Tl = Tg.copy()
            Tl[2, 3] = max(z_carry - self.base[2], Tg[2, 3] + 0.05)
            Ta = Tl.copy()
            Ta[:2, 3] = (bp - self.base)[:2]
            Tr = Ta.copy()
            Tr[2, 3] += 0.08
            ph += [Phase("lift", Tl, 1.0), Phase("above_bowl", Ta, 1.0), Phase("release", Ta, 0.0, dwell=GRIP_DWELL),
                   Phase("retreat", Tr, 0.0), Phase("rest", Tr, 0.0, hold=True)]
            return ph
        d = drawer_targets(u)
        return [Phase("close_fingers", None, 1.0, dwell=GRIP_DWELL), Phase("above_front", self._F(d["above_front"]), 1.0),
                Phase("pre_push", self._F(d["pre_push"]), 1.0, tol=FINE_TOL, speed=FINE_SPEED),
                Phase("push_end", self._F(d["push_end"]), 1.0, tol=FINE_TOL, speed=FINE_SPEED),
                Phase("rest", self._F(d["push_end"]), 1.0, hold=True)]

    def _refresh(self) -> None:
        """Recompute the way-points from the true scene until the grasp closes / the push starts."""
        if self.frozen:
            return
        name = self.phases[self.k].name
        if name in ("close", "push_end", "lift", "rest"):
            self.frozen = True
            return
        new = self._phases()
        for p_old, p_new in zip(self.phases, new):
            if p_old.T is not None and p_new.T is not None:
                p_old.T = p_new.T

    # ------------------------------------------------------------------ requests
    def _reached(self, T0: np.ndarray, ph: Phase) -> bool:
        if ph.T is None:
            return True
        return bool(np.linalg.norm(T0[:3, 3] - ph.T[:3, 3]) <= ph.tol and _rot_angle(T0[:3, :3], ph.T[:3, :3]) <= ROT_TOL)

    def _advance(self, T0: np.ndarray) -> None:
        while True:
            ph = self.phases[self.k]
            if ph.hold or self.k == len(self.phases) - 1:
                return
            # a dwell phase (gripper or hold at the previous way-point) ends on time; a motion phase when reached
            done = self.steps_in_phase >= ph.dwell if ph.dwell > 0 else self._reached(T0, ph)
            if not done and self.steps_in_phase >= PHASE_TIMEOUT:
                self.timeouts.append(ph.name)
                done = True
            if not done:
                return
            self.k += 1
            self.steps_in_phase = 0
            nxt = self.phases[self.k]
            if not (nxt.T is not None and ph.T is not None and np.allclose(nxt.T, ph.T)):
                self.I[:] = 0.0

    def _plan(self, q0: np.ndarray, T0: np.ndarray, ph: Phase, n: int) -> tuple[np.ndarray, int]:
        Tt = T0 if ph.T is None else ph.T
        if ph.T is None and self.phases[self.k].name == "close_fingers":
            Tt = getattr(self, "_T_hold", None)
            if Tt is None:
                self._T_hold = Tt = T0.copy()
        dp = Tt[:3, 3] - T0[:3, 3]
        dist = float(np.linalg.norm(dp))
        ang = _rot_angle(T0[:3, :3], Tt[:3, :3])
        step_p = ph.speed / CONTROL_HZ
        step_r = ROT_SPEED / CONTROL_HZ
        n_need = max(dist / step_p, ang / step_r)
        qs = []
        seed = q0
        for k in range(1, n + 1):
            s = 1.0 if n_need <= 1e-9 else min(1.0, k / n_need)
            T = pose(T0[:3, 3] + s * dp, _slerp_R(T0[:3, :3], Tt[:3, :3], s))
            q, ok, pe, re = self.chain.ik(T[None], seed[None], max_iters=100, pos_tol=1e-5, rot_tol=1e-4)
            qs.append(q[0])
            seed = q[0]
        return np.asarray(qs), int(np.ceil(n_need - 1e-9)) if n_need <= n else n + 1

    def chunk(self, q: np.ndarray, n: int = REPLAN_EVERY) -> np.ndarray:
        """Actions (n, 8) for the next n steps, from the joint angles q (7,) the oracle is given."""
        q = np.asarray(q, dtype=float)
        T0 = self.chain.fk(q)
        self._refresh()
        self._advance(T0)
        ph = self.phases[self.k]
        qs, n_reach = self._plan(q, T0, ph, n)
        if n_reach <= I_STEPS:  # within I_STEPS plan steps of the way-point
            self.I = np.clip(self.I + KI * (qs[-1] - q), -I_MAX, I_MAX)
        a, b, c, w, dq_max = self.droid
        arm = np.zeros((n, 7))
        qh, dqp = q.copy(), self._dq_pred.copy()
        for k in range(n):
            want = qs[k] + self.I - qh  # motion wanted in this step (to the plan's next joint target)
            sv = (want - a * dqp - c) / b
            d = np.sign(sv) * (np.abs(sv) + w)  # inverse of the dead band
            if self.form == "velocity":
                v = d / 0.2
                m = np.abs(v).max()
                v = v / m if m > 1.0 else v  # DROID's joint_velocity_to_delta
                arm[k], d = v, 0.2 * v
            else:
                arm[k] = qh + d
            dq = np.clip(a * dqp + b * np.sign(d) * np.maximum(np.abs(d) - w, 0.0) + c, -dq_max, dq_max)
            qh, dqp = qh + dq, dq
        self._dq_pred = dqp
        grip = np.full((n, 1), ph.grip)
        self.log.append({"phase": ph.name, "k": self.k, "tool_err_m": None if ph.T is None else float(np.linalg.norm(T0[:3, 3] - ph.T[:3, 3])),
                         "I_max": float(np.abs(self.I).max())})
        self.steps_in_phase += n
        return np.concatenate([arm, grip], axis=1)

    @property
    def phase(self) -> str:
        return self.phases[self.k].name
