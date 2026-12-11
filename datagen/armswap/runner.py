"""Closed-loop runner of the arm-swap experiment (dry runs: datagen/armswap/check_runner.py).

One runner for every condition. Every REPLAN_EVERY steps it builds the model input (two images, 7 Franka joint angles,
gripper position, instruction), queries the policy (a server on 127.0.0.1, or the oracle, oracle.py), and executes the
first REPLAN_EVERY actions of the returned chunk.

Conditions:
  A  the simulated DROID Franka (datagen/armswap/franka_robotiq.py) executes the actions; the model sees the Franka
     (Enlight and pad absent). Joint-velocity actions in control mode droid_joint_velocity, joint targets in
     droid_joint_position.
  B  the bridge: virtual Franka (bridge/adapters/virtual_franka.py, profile table_pad; `franka_response` for
     joint-velocity actions, its absolute-target form for joint targets) -> canonical tool target (Enlight base frame)
     -> SafetyEnvelope (bridge/configs/safety_table_pad.yaml, clipped commands counted) -> Enlight IK (enlight_ik
     below) -> the simulated Enlight (pd_joint_pos, gripper pad gap from the bridge's mapping 0.085 (1 - g)).
     The model sees the swapped images: Enlight, Grav and pad hidden, the Franka + Robotiq ghost drawn with its pad
     centre at the Grav's grasp centre, its opening = the Grav's pad gap, its arm = the Franka IK solution seeded with
     (closest to) the virtual Franka's state.
  C  as B, but the model sees the raw images (the Enlight visible).
State feedback in B and C (sync): `threshold` = the bridge's rule, at every re-plan the virtual Franka is reset to the
Franka IK of the Enlight's actual tool pose only if it is more than 3 cm / 0.2 rad away (VirtualFranka.maybe_resync);
`replan` = it is reset at every re-plan (VirtualFranka.resync). The joint angles sent to the model are the virtual
Franka's; the gripper position sent is the Grav's measured gap through the bridge's mapping (A: the Robotiq's, DROID's
own 1 - width / 0.085).

Images: the sensor cameras render 320 x 180; the request is built by the model's wrapper (bridge/policies/
pi05_droid.py, pi05_droid_jointpos_polaris.py), which resizes with padding to 224 x 224 exactly as openpi's DROID
client does (openpi_client.image_tools.resize_with_pad).

Enlight IK: damped least squares on the bridge's Enlight chain (bridge/core/twin.py enlight_chain, soft joint limits,
tool grav_tcp), seeded with the previous joint target, with J3 (upper-arm roll) held at its value (weight 0), as the
expert generator does (datagen/armswap/expert.py CellKinematics: over this cell's work area the Enlight's upper arm
is near vertical, J1 and J3 align, and an unweighted step flips motion between them). A target the IK cannot reach
within 1 mm / 1 deg is sent as its best approximation and counted.

Joint-rate limit: the joint target sent to the Enlight changes by at most the joint's URDF velocity limit per control
step (bridge/assets/enlight_l.urdf: 2.4958 rad/s for J1-J4, 5.8119 rad/s for J5-J7; rate_limit below), and the next IK
solve is seeded with that limited target. Without it, an IK solve that does not converge can move a joint by more than
a radian in one control step. Steps at which the limit acted are counted (joint_rate_limited).

Logged per step (npz, one file per episode): the executed action, the robot state (both condition-A and B/C
quantities), the virtual Franka's state and grasp centre (B, C), E2, envelope clipping, IK results, contact force and
whether the force limit acted, object / bowl / drawer state, the task's predicate flags, and the flattened simulator
state (env.get_state()). Per query: the arrays sent to the model (both 224 x 224 images, uint8; joint and gripper
values; the prompt) with their sha256, the raw response, and the ghost's joint angles and IK result (B).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
import time

import numpy as np

REPLAN_EVERY = 8
CONTROL_HZ = 15.0
EPISODE_STEPS = 450
NEAR_OBJECT_M = 0.10  # E1 and E2's "within 10 cm of the object"
REACHED_M = 0.03
LIFTED_M = 0.03
MOVED_M = 0.02
CLOSED_M = 0.01
WORK_AREA_M = 0.5  # an object or bowl farther than this from where it started, or 5 cm below the table top
J3_INDEX = 2
IK_TOL_POS = 1e-3
IK_TOL_ROT = np.radians(1.0)
TASKS = {"bowl": "ArmSwapPutInBowl-v1", "drawer": "ArmSwapCloseDrawer-v1"}
CONDITIONS = ("A", "B", "C")


def sha256(a) -> str:
    if isinstance(a, str):
        return hashlib.sha256(a.encode()).hexdigest()
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.dtype.str.encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


# ----------------------------------------------------------------------------------------------- policies
class ServerPolicy:
    """A model behind openpi's websocket protocol on 127.0.0.1 (or a dummy server speaking it)."""

    def __init__(self, model: str, port: int, host: str = "127.0.0.1", form: str | None = None):
        from bridge.policies.common import PolicyClient

        assert host in ("127.0.0.1", "localhost"), "servers are loopback only"
        self.model = model
        self.form = form or form_of(model)
        self.wrapper = wrapper_for_form(self.form)
        self.client = PolicyClient(host, port)

    def request(self, obs) -> dict:
        return self.wrapper.build_request(obs)

    def infer(self, req: dict, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        from openpi_client import msgpack_numpy

        self.last_wire = {"wire_sha256": hashlib.sha256(msgpack_numpy.Packer().pack(req)).hexdigest()}
        resp = self.client.infer(req)
        if "request_sha256" in resp:  # the dummy servers echo a hash of the request as they received it
            self.last_wire["server_request_sha256"] = str(resp["request_sha256"])
            self.last_wire["wire_ok"] = self.last_wire["server_request_sha256"] == self.last_wire["wire_sha256"]
        ch = self.wrapper.native_chunk(resp, REPLAN_EVERY)
        arm = ch["joint_velocity"] if self.form == "velocity" else ch["joint_position"]
        return np.concatenate([arm, ch["gripper"][:, None]], axis=1), np.asarray(resp["actions"], dtype=np.float64)


class OraclePolicy:
    """The scripted policy (datagen/armswap/oracle.py): no images used; the request is still built (and logged)
    with pi05_droid's request builder, so the clips can show the images a model receives."""

    def __init__(self, form: str, script: str, env):
        from bridge.policies import pi05_droid

        from datagen.armswap.oracle import Oracle

        self.model = f"oracle_{form}"
        self.form = form
        self.wrapper = pi05_droid
        self.oracle = Oracle(env, form, script)

    def request(self, obs) -> dict:
        return self.wrapper.build_request(obs)

    def infer(self, req: dict, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a = self.oracle.chunk(q, REPLAN_EVERY)
        return a, a.copy()

    def phase(self) -> str:
        return self.oracle.phases[self.oracle.k].name


def form_of(model: str) -> str:
    return "position" if ("jointpos" in model or model.endswith("position")) else "velocity"


def wrapper_for_form(form: str):
    """The request builder and client post-processing of the models that speak this action form (pi05_droid: joint
    velocities; pi05_droid_jointpos_polaris: absolute joint targets). Both build the same request."""
    from bridge.policies import pi05_droid, pi05_droid_jointpos_polaris

    return pi05_droid_jointpos_polaris if form == "position" else pi05_droid


# ----------------------------------------------------------------------------------------------- Enlight IK
class EnlightIK:
    def __init__(self):
        from bridge.core.twin import enlight_chain

        self.chain = enlight_chain(with_gripper=True)
        self.w = np.ones(7)
        self.w[J3_INDEX] = 0.0

    def solve(self, T: np.ndarray, q_seed: np.ndarray, iters: int = 60, damping: float = 1e-3) -> tuple[np.ndarray, bool, float, float]:
        from bridge.core.transforms import rotvec_error

        q = np.asarray(q_seed, dtype=float).copy()
        W = np.diag(self.w)
        pe = re = np.inf
        for _ in range(iters):
            J, Tc = self.chain.jacobian(q[None])
            J, Tc = J[0], Tc[0]
            ep = T[:3, 3] - Tc[:3, 3]
            er = rotvec_error(T[None, :3, :3], Tc[None, :3, :3])[0]
            pe, re = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
            if pe < 1e-5 and re < 1e-4:
                break
            e = np.r_[ep, er]
            dq = W @ J.T @ np.linalg.solve(J @ W @ J.T + damping ** 2 * np.eye(6), e)
            q = np.clip(q + dq, self.chain.lower, self.chain.upper)
        Tc = self.chain.fk(q)
        pe = float(np.linalg.norm(T[:3, 3] - Tc[:3, 3]))
        re = float(np.linalg.norm(rotvec_error(T[None, :3, :3], Tc[None, :3, :3])[0]))
        return q, bool(pe <= IK_TOL_POS and re <= IK_TOL_ROT), pe, re


# ----------------------------------------------------------------------------------------------- the episode
@dataclasses.dataclass
class EpisodeSpec:
    task: str  # bowl | drawer
    condition: str  # A | B | C
    model: str  # pi05_droid | pi05_droid_jointpos_polaris | oracle_velocity | oracle_position | dummy_* (+ form)
    seed: int
    sync: str = "threshold"  # threshold | replan (B, C)
    port: int | None = None
    steps: int = EPISODE_STEPS
    store_images: bool = True
    form: str | None = None  # for dummy servers: the action form they speak


def rate_limit(q_prev: np.ndarray, q_new: np.ndarray, vel_limit: np.ndarray, hz: float = CONTROL_HZ) -> tuple[np.ndarray, bool]:
    """The joint target q_new, moved at most vel_limit / hz per joint from q_prev; and whether that limit acted."""
    step = np.asarray(vel_limit, dtype=float) / hz
    dq = np.asarray(q_new, dtype=float) - np.asarray(q_prev, dtype=float)
    limited = bool(np.any(np.abs(dq) > step))
    return np.asarray(q_prev, dtype=float) + np.clip(dq, -step, step), limited


def make_env(task: str, robot: str, control_mode: str):
    import gymnasium as gym

    import datagen.armswap.tasks  # noqa: F401
    from datagen.armswap import swap_views as SV

    return gym.make(TASKS[task], robot=robot, obs_mode="none", control_mode=control_mode, sim_backend="physx_cpu",
                    max_episode_steps=10 ** 6, sensor_configs=dict(shader_pack=SV.SHADER))


def rot_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def T_of(pose) -> np.ndarray:
    return pose.to_transformation_matrix()[0].double().cpu().numpy()


def pose7_to_T(p7: np.ndarray) -> np.ndarray:
    from bridge.core.transforms import pose7_to_matrix

    return pose7_to_matrix(np.asarray(p7, dtype=float))


class Episode:
    def __init__(self, spec: EpisodeSpec, out_dir: pathlib.Path):
        from bridge.adapters.virtual_franka import VirtualFranka
        from bridge.core.safety import SafetyConfig, SafetyEnvelope
        import yaml

        from datagen.armswap import cell
        from datagen.armswap.swap_views import GhostDriver

        self.spec = spec
        self.out_dir = pathlib.Path(out_dir)
        form = spec.form or (form_of(spec.model) if not spec.model.startswith("oracle") else spec.model.split("_")[1])
        self.form = form
        robot = "franka" if spec.condition == "A" else "enlight"
        cm = f"droid_joint_{form}" if robot == "franka" else "pd_joint_pos"
        self.env = make_env(spec.task, robot, cm)
        self.env.reset(seed=spec.seed, options={"reconfigure": True})
        self.u = self.env.unwrapped
        self.al = cell.alignment()
        self.T_world_F = np.eye(4)
        self.T_world_F[:3, 3] = cell.franka_base_world()
        self.T_world_E = self.T_world_F @ self.al.T_F_E
        self.prompt = self.u.instruction_text(0)
        if spec.model.startswith("oracle"):
            self.policy = OraclePolicy(form, spec.task, self.env)
        else:
            self.policy = ServerPolicy(spec.model, spec.port, form=form)
        if robot == "enlight":
            self.ik = EnlightIK()
            self.q_cmd = self.u.agent.arm_qpos[0].double().cpu().numpy().copy()
            cfg = yaml.safe_load(open(pathlib.Path(__file__).resolve().parents[2] / "bridge/configs/safety_table_pad.yaml"))
            self.envelope = SafetyEnvelope(SafetyConfig.from_dict(cfg), arm_id="enlight")
            self.vf = VirtualFranka(self.al, cell.start_q_franka())
            self.vf.resync(self.measured_pose7())  # q_v = Franka IK of the Enlight's actual tool pose
            self.vf.n_resync = 0
            self.ghost = GhostDriver(self.u) if spec.condition == "B" else None
        self.obj0 = self.u.obj.pose.p[0].cpu().numpy().copy() if spec.task == "bowl" else None
        self.bowl0 = self.u.bowl.pose.p[0].cpu().numpy().copy() if spec.task == "bowl" else None
        self.open0 = float(self.u.opening[0]) if spec.task == "drawer" else None

    # ---------------------------------------------------------------- state
    def measured_pose7(self) -> np.ndarray:
        """The Enlight's actual tool (grav_tcp = grasp centre) pose7 in its base frame, canonical quaternion."""
        x = self.u.agent.tcp_pose7_base
        return (x() if callable(x) else x)[0].double().cpu().numpy()

    def gripper_position(self) -> float:
        w = float(self.u.agent.gripper_width[0])
        if self.spec.condition == "A":
            from datagen.armswap.franka_robotiq import DROID_GRIPPER_MAX_WIDTH

            return float(np.clip(1.0 - w / DROID_GRIPPER_MAX_WIDTH, 0.0, 1.0))
        return float(np.clip(self.al.width_to_gripper(w), 0.0, 1.0))

    def policy_joints(self) -> np.ndarray:
        if self.spec.condition == "A":
            return self.u.agent.arm_qpos[0].double().cpu().numpy()
        return self.vf.q_v.copy()

    def target_point(self) -> np.ndarray:
        """Bowl: the object's centre; drawer: the push point in front of the handle (world)."""
        if self.spec.task == "bowl":
            return self.u.obj.pose.p[0].double().cpu().numpy()
        return self.u.push_tcp_pos()[0].double().cpu().numpy()

    # ---------------------------------------------------------------- one query
    def observe(self) -> tuple[dict, dict]:
        from bridge.policies.common import DroidObs

        info = {}
        if self.spec.condition == "B":
            self.ghost.q = self.vf.q_v.copy()  # the IK solution closest to the virtual Franka's state
            g = self.ghost.place()
            info = {"ghost_q": g["q"], "ghost_ik_ok": g["ik_ok"], "ghost_pad_pos_err_mm": g["pad_pos_err_mm"],
                    "ghost_pad_rot_err_deg": g["pad_rot_err_deg"]}
        mode = "swapped" if self.spec.condition == "B" else "raw"
        im = self.u.capture(mode=mode, cams=("exterior", "wrist"))
        self.last_raw_images = {uid: im[uid]["rgb"] for uid in ("exterior", "wrist")}  # 320 x 180, before the resize
        obs = DroidObs(im["exterior"]["rgb"], im["wrist"]["rgb"], self.policy_joints(), np.zeros(6),
                       self.gripper_position(), self.prompt)
        req = self.policy.request(obs)
        return req, info

    # ---------------------------------------------------------------- one control step
    def act(self, a: np.ndarray) -> dict:
        rec = {}
        if self.spec.condition == "A":
            self.env.step(a.astype(np.float32))
            return rec
        if self.form == "velocity":
            tgt7, width = self.vf.apply(a[:7], float(a[7]))
        else:
            tgt7, width = self.vf.apply_target(a[:7], float(a[7]))
        cur7 = self.measured_pose7()
        tgt7c, wc, viol = self.envelope.apply(cur7, tgt7, width, dt=1.0 / CONTROL_HZ)
        q_ik, ok, pe, re = self.ik.solve(pose7_to_T(tgt7c), self.q_cmd)
        q, limited = rate_limit(self.q_cmd, q_ik, self.ik.chain.vel_limit)
        self.q_cmd = q
        self.env.step(np.r_[q, wc].astype(np.float32))
        rec.update(clipped=len(viol) > 0, clip_kinds=",".join(v.kind for v in viol), ik_ok=ok, ik_pos_err_m=pe,
                   ik_rot_err_rad=re, joint_rate_limited=limited)
        return rec

    # ---------------------------------------------------------------- run
    def run(self) -> dict:
        import torch

        from datagen.armswap import oracle as OR

        sp, u = self.spec, self.u
        steps, queries = [], []
        imgs = {"exterior": [], "wrist": []}
        states = []
        chunk = None
        t0 = time.time()
        for t in range(sp.steps):
            if t % REPLAN_EVERY == 0:
                resync = False
                if sp.condition != "A":
                    if sp.sync == "replan":
                        self.vf.resync(self.measured_pose7())
                        resync = True
                    else:
                        resync = self.vf.maybe_resync(self.measured_pose7())
                req, qinfo = self.observe()
                q_sent = np.asarray(req["observation/joint_position"], dtype=float)
                chunk, raw = self.policy.infer(req, q_sent)
                qrec = {"t": t, "resync": bool(resync), "q_sent": q_sent.tolist(),
                        "gripper_sent": float(np.asarray(req["observation/gripper_position"]).reshape(-1)[0]),
                        "sha256": {k: sha256(v) for k, v in req.items()}, "raw": np.asarray(raw).tolist(),
                        "chunk": chunk.tolist()}
                qrec.update({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in qinfo.items()})
                if hasattr(self.policy, "phase"):
                    qrec["oracle_phase"] = self.policy.phase()
                qrec.update(getattr(self.policy, "last_wire", {}))
                queries.append(qrec)
                if sp.store_images:
                    imgs["exterior"].append(req["observation/exterior_image_1_left"])
                    imgs["wrist"].append(req["observation/wrist_image_left"])
            a = np.asarray(chunk[t % REPLAN_EVERY], dtype=float)
            lim = u.arm_limiter()
            rec = self.act(a)
            info = {k: (v[0].item() if hasattr(v, "shape") and v.numel() == 1 else v) for k, v in u.evaluate().items()
                    if isinstance(v, torch.Tensor)}
            tcp_w = T_of(u.agent.tcp_pose)
            row = {"t": t, "action": a.tolist(), "grip_cmd": float(a[7]),
                   "tcp_world": tcp_w[:3, 3].tolist(), "tcp_R": tcp_w[:3, :3].tolist(),
                   "gap": float(u.agent.gripper_width[0]), "q": u.agent.arm_qpos[0].double().cpu().numpy().tolist(),
                   "force_max": float(lim.step_max_force) if lim is not None else 0.0,
                   "force_active": bool(lim.step_active) if lim is not None else False}
            row.update(rec)
            for k in ("success", "success_now", "obj_in_bowl", "obj_rests_in_bowl", "is_grasped", "grasp_valid",
                      "gripper_open", "gripper_clear", "drawer_closed", "is_robot_static", "opening"):
                if k in info:
                    row[k] = float(info[k]) if k == "opening" else bool(info[k])
            p_tgt = self.target_point()
            row["target_point"] = p_tgt.tolist()
            row["tool_to_target_m"] = float(np.linalg.norm(tcp_w[:3, 3] - p_tgt))
            row["tool_to_target_h_m"] = float(np.linalg.norm(tcp_w[:2, 3] - p_tgt[:2]))
            if sp.task == "bowl":
                row["obj_pos"] = u.obj.pose.p[0].double().cpu().numpy().tolist()
                row["obj_quat"] = u.obj.pose.q[0].double().cpu().numpy().tolist()
                row["bowl_pos"] = u.bowl.pose.p[0].double().cpu().numpy().tolist()
                row["obj_rest_z"] = float(u.obj_rest_z[0]) if hasattr(u.obj_rest_z, "shape") else float(u.obj_rest_z)
            else:
                row["drawer_contact"] = self.drawer_contact()
            if sp.condition != "A":
                # E2 at the grasp centres: the virtual Franka's (canonical TCP of q_v) against the Enlight's grav_tcp,
                # both in the Enlight base frame (T_gc_tcp = identity in this profile)
                Tv = pose7_to_T(self.vf.tcp_target())
                Tm = pose7_to_T(self.measured_pose7())
                row["vf_q"] = self.vf.q_v.tolist()
                row["vf_tcp_world"] = (self.T_world_E @ Tv)[:3, 3].tolist()
                row["e2_mm"] = 1000.0 * float(np.linalg.norm(Tv[:3, 3] - Tm[:3, 3]))
                row["e2_deg"] = rot_deg(Tv[:3, :3], Tm[:3, :3])
                dp, dr = self.vf.drift(self.measured_pose7())  # the bridge's resync measure (flange frames)
                row["drift_flange_mm"], row["drift_flange_deg"] = 1000.0 * dp, float(np.degrees(dr))
            steps.append(row)
            states.append(u.get_state()[0].cpu().numpy().astype(np.float32))
        res = self.summarise(steps, queries)
        res["wall_s"] = round(time.time() - t0, 1)
        self.save(steps, queries, imgs, np.stack(states), res)
        self.env.close()
        return res

    def drawer_contact(self) -> bool:
        u = self.u
        robot = {l.name for l in u.agent.robot.links}
        unit = set()
        for l in u.unit.links:
            unit.add(l.name)
        for c in u.scene.get_contacts():
            n0, n1 = c.bodies[0].entity.name, c.bodies[1].entity.name
            a = any(n0.endswith(r) for r in robot) and any(n1.endswith(x) for x in unit)
            b = any(n1.endswith(r) for r in robot) and any(n0.endswith(x) for x in unit)
            if (a or b) and sum(np.linalg.norm(p.impulse) for p in c.points) > 0:
                return True
        return False

    # ---------------------------------------------------------------- metrics
    def summarise(self, steps: list[dict], queries: list[dict]) -> dict:
        sp = self.spec
        T = len(steps)
        succ = [s.get("success", False) for s in steps]
        res = {"spec": dataclasses.asdict(sp), "form": self.form, "prompt": self.prompt, "steps": T,
               "success": bool(any(succ)), "success_step": int(np.argmax(succ)) if any(succ) else None}
        d = np.array([s["tool_to_target_m"] for s in steps])
        res["min_tool_to_target_m"] = float(d.min())
        res["within_5cm_of_target"] = bool(d.min() <= 0.05)

        def first(flags):
            flags = list(flags)
            return int(np.argmax(flags)) if any(flags) else None

        if sp.task == "bowl":
            rest_z = steps[0]["obj_rest_z"]
            held = [s["is_grasped"] for s in steps]
            lifted = [s["is_grasped"] and (s["obj_pos"][2] - rest_z) >= LIFTED_M for s in steps]
            released = [s["obj_rests_in_bowl"] and s["gripper_open"] and not s["is_grasped"] for s in steps]
            ladder = {"reached": first(x <= REACHED_M for x in d), "grasped": first(s["grasp_valid"] for s in steps),
                      "lifted": first(lifted), "in_bowl": first(s["obj_in_bowl"] for s in steps),
                      "released_at_rest": first(released), "success": res["success_step"]}
            # E1: the first step at which the gripper command turns to closed within 10 cm of the object
            e1 = None
            for t in range(T):
                prev = steps[t - 1]["grip_cmd"] if t > 0 else 0.0
                if steps[t]["grip_cmd"] > 0.5 >= prev and d[t] <= NEAR_OBJECT_M:
                    e1 = {"step": t, "dist_3d_m": float(d[t]), "dist_h_m": float(steps[t]["tool_to_target_h_m"]), "marked_min": False}
                    break
            if e1 is None:
                t = int(np.argmin(d))
                e1 = {"step": t, "dist_3d_m": float(d[t]), "dist_h_m": float(steps[t]["tool_to_target_h_m"]), "marked_min": True}
            res["e1"] = e1
            # E3: horizontal object-to-bowl-centre distance at the step the object is let go
            e3 = None
            for t in range(1, T):
                if held[t - 1] and not held[t] and steps[t]["grip_cmd"] <= 0.5:
                    o, b = np.array(steps[t]["obj_pos"]), np.array(steps[t]["bowl_pos"])
                    e3 = {"step": t, "dist_h_m": float(np.linalg.norm(o[:2] - b[:2]))}
                    break
            res["e3"] = e3
            o = np.array([s["obj_pos"] for s in steps])
            b = np.array([s["bowl_pos"] for s in steps])
            res["left_work_area"] = {
                "object": bool(np.any(np.linalg.norm(o[:, :2] - self.obj0[:2], axis=1) > WORK_AREA_M) or np.any(o[:, 2] < -0.05)),
                "bowl": bool(np.any(np.linalg.norm(b[:, :2] - self.bowl0[:2], axis=1) > WORK_AREA_M) or np.any(b[:, 2] < -0.05))}
        else:
            op = np.array([s["opening"] for s in steps])
            ladder = {"touched": first(s["drawer_contact"] for s in steps),
                      "moved": first(self.open0 - x >= MOVED_M for x in op),
                      "closed": first(x <= CLOSED_M for x in op), "success": res["success_step"]}
            res["opening_start_m"], res["opening_end_m"] = self.open0, float(op[-1])
            res["left_work_area"] = {"object": False, "bowl": False}
        res["ladder"] = ladder
        res["counts"] = {"force_limit_steps": int(sum(s["force_active"] for s in steps)),
                         "force_max_n": float(max(s["force_max"] for s in steps))}
        if sp.condition != "A":
            e2 = np.array([s["e2_mm"] for s in steps])
            e2r = np.array([s["e2_deg"] for s in steps])
            near = d <= NEAR_OBJECT_M
            res["e2"] = {"all_median_mm": float(np.median(e2)), "all_p90_mm": float(np.percentile(e2, 90)),
                         "free_median_mm": float(np.median(e2[~near])) if (~near).any() else None,
                         "near_median_mm": float(np.median(e2[near])) if near.any() else None,
                         "all_median_deg": float(np.median(e2r)),
                         "free_median_deg": float(np.median(e2r[~near])) if (~near).any() else None,
                         "near_median_deg": float(np.median(e2r[near])) if near.any() else None,
                         "near_steps": int(near.sum())}
            res["counts"].update(clipped_commands=int(sum(s["clipped"] for s in steps)),
                                 enlight_ik_failures=int(sum(not s["ik_ok"] for s in steps)),
                                 joint_rate_limited=int(sum(s["joint_rate_limited"] for s in steps)),
                                 resyncs=int(sum(q["resync"] for q in queries)))
            if sp.condition == "B":
                res["counts"]["ghost_ik_failures"] = int(sum(not q["ghost_ik_ok"] for q in queries))
                res["ghost_pad_pos_err_mm_max"] = float(max(q["ghost_pad_pos_err_mm"] for q in queries))
        res["queries"] = len(queries)
        wq = [q for q in queries if "wire_ok" in q]
        if wq:
            res["wire"] = {"checked": len(wq), "ok": int(sum(bool(q["wire_ok"]) for q in wq))}
        return res

    def save(self, steps, queries, imgs, states, res) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        stem = self.out_dir / f"seed{self.spec.seed}"
        arrays = {"states": states}
        if self.spec.store_images and imgs["exterior"]:
            arrays["img_exterior"] = np.stack(imgs["exterior"])
            arrays["img_wrist"] = np.stack(imgs["wrist"])
        np.savez_compressed(f"{stem}.npz", **arrays)
        (pathlib.Path(f"{stem}_steps.json")).write_text(json.dumps(steps))
        (pathlib.Path(f"{stem}_queries.json")).write_text(json.dumps(queries))
        (pathlib.Path(f"{stem}.json")).write_text(json.dumps(res, indent=1))


def quiet_envelope() -> None:
    """The SafetyEnvelope logs a warning per clamped command; the runner counts them per step instead."""
    import logging

    logging.getLogger("bridge.core.safety").setLevel(logging.ERROR)


def run_episode(spec: EpisodeSpec, out_root: pathlib.Path) -> dict:
    quiet_envelope()
    model = spec.model + (f"_{spec.form}" if spec.model.startswith("dummy") and spec.form else "")
    sub = f"{model}/{spec.task}/{spec.condition}" + (f"_{spec.sync}" if spec.condition != "A" else "")
    return Episode(spec, pathlib.Path(out_root) / sub).run()
