"""Checks of the Enlight L + Grav ManiSkill agent. Writes $DG_LOGS/robot_checks/robot_checks.json and prints a table.

  (a) both reference flange positions within 1 mm; joint limits and efforts equal to the URDF
      (+ FK of the simulated robot against the bridge's KinematicTwin chain, the bridge's convention)
  (b) commanded width against measured pad gap within 1 mm at 0, 25, 50, 60, 75 and 100 mm, and the
      reported width equals the pad gap (pad gap measured from the simulated collision geometry)
  (c) grasp and hold of a 4 cm cube and a 66 mm cylinder: grasp, lift 0.15 m, hold 2 s, move sideways at
      the SafetyEnvelope speed limit, without slipping; >= 95% of 100 trials on the CPU backend and of 1024
      parallel environments on the GPU backend
  (d) 5 cm tool-frame steps in pd_ee_pose: settle within 2 mm in under 0.5 s with less than 5% overshoot;
      equivalent first-order lag at CONTROL_HZ

Usage: source env.sh && $DG_PY datagen/scripts/check_robot.py [--parts abcd] [--gpu_envs 1024]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import time
import xml.etree.ElementTree as ET

import gymnasium as gym
import numpy as np
import torch

import mani_skill.envs  # noqa: F401
from mani_skill.utils.structs.pose import Pose

import datagen.agents.enlight as E
import datagen.tasks.grasp_test as GT
from datagen import config as C
from datagen.agents import grav
from datagen.utils.gpu import require_gpu_memory

OUT = pathlib.Path(os.environ["DG_LOGS"]) / "robot_checks"
TABLE_Z_BASE = -C.enlight_base_world()[2]  # table top in the base frame (-0.15 m)
# "Without slipping" (part c): from the end of the lift to the
# end of the settle after the sideways move, the object moves at most 5 mm and turns at most 5 deg in the
# tool frame.
SLIP_MAX_M = 0.005
SLIP_MAX_DEG = 5.0


def make_env(object_kind="none", backend="physx_cpu", num_envs=1, control_mode="pd_ee_pose", **kw):
    return gym.make(
        "EnlightGraspTest-v1",
        object_kind=object_kind,
        control_mode=control_mode,
        sim_backend=backend,
        num_envs=num_envs,
        obs_mode="state_dict",
        **kw,
    )


# ------------------------------------------------------------------------------------------------ (a)
def part_a() -> dict:
    env = make_env(control_mode="pd_joint_pos")
    env.reset(seed=0)
    u = env.unwrapped
    r = u.agent.robot
    res = {}
    for name, qa, ref in [("q=0", np.zeros(7), [0.0, 0.0, 1.012]), ("q=reference", E.HOME_Q, [0.4009, 0.0, 0.1202])]:
        r.set_qpos(torch.tensor(np.concatenate([qa, E.gripper_qpos(0.1)])[None], dtype=torch.float32))
        fl = (u.agent.base_link.pose.inv() * r.links_map["flange"].pose).p[0].numpy()
        err = float(np.linalg.norm(fl - np.array(ref)))
        res[name] = {"flange_m": fl.round(6).tolist(), "reference_m": ref, "error_mm": err * 1000, "pass": err < 1e-3}
    # joint limits and efforts vs the raw URDF (xacro output)
    raw = ET.parse(pathlib.Path(os.environ["DG_ASSETS"]) / "enlight_l_grav/enlight_l_grav_raw.urdf").getroot()
    urdf = {j.get("name"): j.find("limit") for j in raw.findall("joint") if j.find("limit") is not None}
    rows = []
    ok = True
    arm_ctrl = u.agent.controller.controllers["arm"]
    for i, jn in enumerate(E.ARM_JOINTS):
        lim = urdf[jn]
        lo, hi, eff = float(lim.get("lower")), float(lim.get("upper")), float(lim.get("effort"))
        sj = r.active_joints_map[jn]._objs[0]
        slo, shi = [float(x) for x in sj.get_limits()[0]]
        sf = float(sj.get_force_limit())
        row = {"joint": jn, "urdf_lower": lo, "urdf_upper": hi, "sim_lower": slo, "sim_upper": shi,
               "urdf_effort": eff, "sim_drive_force_limit": sf, "sim_stiffness": float(sj.get_stiffness())}
        row["pass"] = abs(slo - lo) < 1e-5 and abs(shi - hi) < 1e-5 and abs(sf - eff) < 1e-6
        ok &= row["pass"]
        rows.append(row)
    res["joints"] = rows
    res["limits_and_efforts_pass"] = bool(ok)
    # The commanded joint targets are clipped to the bridge's soft limits (pd_joint_pos) or IK-limited to them
    res["command_limits"] = {"lower": arm_ctrl._get_joint_limits()[:, 0].tolist(), "upper": arm_ctrl._get_joint_limits()[:, 1].tolist()}
    # FK of the simulated robot vs the bridge's KinematicTwin chain (base_link -> grav_tcp)
    from bridge.core.twin import enlight_chain

    chain = enlight_chain(with_gripper=True, use_soft_limits=True)
    rng = np.random.default_rng(0)
    qs = rng.uniform(-E.SOFT_LIMIT, E.SOFT_LIMIT, size=(200, 7))
    T_bridge = chain.fk(qs) if hasattr(chain, "fk") else chain.fk_all(qs)[0]
    dp, dr = [], []
    for k, q in enumerate(qs):
        r.set_qpos(torch.tensor(np.concatenate([q, E.gripper_qpos(0.1)])[None], dtype=torch.float32))
        T = u.agent.tcp_pose_base.to_transformation_matrix()[0].numpy()
        dp.append(np.linalg.norm(T[:3, 3] - T_bridge[k][:3, 3]))
        Rd = T[:3, :3].T @ T_bridge[k][:3, :3]
        dr.append(math.acos(np.clip((np.trace(Rd) - 1) / 2, -1, 1)))
    res["fk_vs_bridge_twin"] = {"n": len(qs), "max_pos_err_mm": float(np.max(dp) * 1000), "max_rot_err_deg": float(np.degrees(np.max(dr)))}
    res["pass"] = bool(res["q=0"]["pass"] and res["q=reference"]["pass"] and ok)
    env.close()
    return res


# ------------------------------------------------------------------------------------------------ (b)
def pad_gap_from_geometry(agent) -> float:
    """Gap between the finger-tip collision shapes (world vertices) along the gripper's closing axis."""
    y_g = agent.gripper_base.pose.to_transformation_matrix()[0, :3, 1].numpy()
    ext = []
    for link, side in ((agent.finger1_link, "left"), (agent.finger2_link, "right")):
        T_l = link.pose.to_transformation_matrix()[0].numpy()
        proj = []
        for s in link._objs[0].get_collision_shapes():
            v = np.asarray(s.get_vertices()) * np.asarray(s.get_scale())
            lp = s.get_local_pose().to_transformation_matrix()
            vw = (T_l @ lp @ np.c_[v, np.ones(len(v))].T).T[:, :3]
            proj.append(vw @ y_g)
        proj = np.concatenate(proj)
        ext.append(proj.max() if side == "left" else proj.min())
    return float(ext[1] - ext[0])


def part_b() -> dict:
    env = make_env(control_mode="pd_joint_pos")
    env.reset(seed=0)
    u = env.unwrapped
    q_arm = u.agent.arm_qpos[0].numpy()
    rows = []
    for w_mm in [0, 25, 50, 60, 75, 100]:
        w = w_mm / 1000
        # 3 s at 15 Hz: the gap ramps at the bridge's Grav speed (0.05 m/s, FlexivArmConfig.gripper_velocity),
        # so the largest change (100 mm from the open reset state to 0 mm) takes 2 s, then it settles
        for _ in range(45):
            env.step(np.concatenate([q_arm, [w]]).astype(np.float32))
        meas = pad_gap_from_geometry(u.agent)
        rep = float(u.agent.gripper_width[0])
        rows.append({"commanded_mm": w_mm, "measured_pad_gap_mm": meas * 1000, "reported_width_mm": rep * 1000,
                     "cmd_minus_measured_mm": (w - meas) * 1000, "reported_minus_measured_mm": (rep - meas) * 1000,
                     "pass": abs(w - meas) <= 1e-3 and abs(rep - meas) <= 1e-4})
    env.close()
    return {"rows": rows, "pass": all(r["pass"] for r in rows),
            "note": "commanded 0 mm is below the reachable minimum gap of 0.17 mm (knuckle lower limit)"}


# ------------------------------------------------------------------------------------------------ (c)
def quat_from_matrix(R: torch.Tensor) -> torch.Tensor:
    from mani_skill.utils.geometry.rotation_conversions import matrix_to_quaternion

    return matrix_to_quaternion(R)


def rot_z(phi: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(phi), torch.sin(phi)
    z, o = torch.zeros_like(phi), torch.ones_like(phi)
    return torch.stack([c, -s, z, s, c, z, z, z, o], -1).reshape(phi.shape + (3, 3))


def grasp_trial_batch(env, kind: str, on_step=None) -> dict:
    """Scripted grasp, lift, hold, sideways move on all parallel environments. Returns per-env results.
    on_step(phase) is called after every control step (diagnostics)."""
    u = env.unwrapped
    dev = u.device
    n = u.num_envs
    hz = C.control_hz()
    step_lim, _ = C.safety_step_limits()
    st = u.robot_state_bridge()
    tcp0 = st["tcp_pose"].clone()
    T_base_inv = u.agent.base_link.pose.inv()
    obj_b = T_base_inv * u.obj.pose
    R_home = torch.tensor([[-1.0, 0, 0], [0, 1.0, 0], [0, 0, -1.0]], device=dev)  # tool z down, y along base y
    if kind == "cube":
        # yaw of the cube about z, folded to [-45, 45] deg: align the closing axis with a face normal
        qo = obj_b.q
        yaw = torch.atan2(2 * (qo[:, 0] * qo[:, 3] + qo[:, 1] * qo[:, 2]), 1 - 2 * (qo[:, 2] ** 2 + qo[:, 3] ** 2))
        phi = torch.remainder(yaw + math.pi / 4, math.pi / 2) - math.pi / 4
        grasp_h = GT.CUBE_HALF + 0.005
    else:
        phi = torch.zeros(n, device=dev)
        grasp_h = 0.06
    R_t = rot_z(phi) @ R_home
    q_t = quat_from_matrix(R_t)
    grasp = obj_b.p.clone()
    grasp[:, 2] = TABLE_Z_BASE + grasp_h
    pre = grasp.clone()
    pre[:, 2] += 0.10
    log = {"speed": [], "phase": "approach"}

    def act(p, q, w):
        a = torch.cat([p, q, torch.full((n, 1), w, device=dev)], dim=1)
        obs, *_ = env.step(a)
        if on_step is not None:
            on_step(log["phase"])
        return obs

    def move(p_from, p_to, speed, q, w):
        dist = torch.linalg.norm(p_to - p_from, dim=1).max().item()
        steps = max(1, int(math.ceil(dist / (speed / hz))))
        for k in range(1, steps + 1):
            prev = u.agent.tcp_pose7_base()[:, :3].clone()
            act(p_from + (p_to - p_from) * (k / steps), q, w)
            log["speed"].append((torch.linalg.norm(u.agent.tcp_pose7_base()[:, :3] - prev, dim=1) * hz).cpu())
        return steps

    # approach (rotate during the first move, pre-close the gripper to the object width + 20 mm: the gripper
    # moves at 0.05 m/s), descend, close, lift, hold, sideways, settle
    w_pre = (2 * GT.CUBE_HALF if kind == "cube" else 2 * GT.CYL_RADIUS) + 0.02
    move(tcp0[:, :3], pre, 0.10, q_t, w_pre)
    for _ in range(5):
        act(pre, q_t, w_pre)
    log["phase"] = "descend"
    move(pre, grasp, 0.05, q_t, w_pre)
    phases = {}

    def snap(name):
        T = u.agent.tcp_pose.inv() * u.obj.pose  # object pose in the tool frame
        phases[name] = (T.p.clone(), T.q.clone())

    log["phase"] = "close"
    for _ in range(20):  # 20 mm at 0.05 m/s = 6 steps, then the grip force builds up
        act(grasp, q_t, 0.0)
    snap("closed")
    lift = grasp.clone()
    lift[:, 2] += 0.15
    log["speed"] = []
    log["phase"] = "lift"
    move(grasp, lift, 0.10, q_t, 0.0)
    snap("lifted")
    log["phase"] = "hold"
    for _ in range(int(2.0 * hz)):
        act(lift, q_t, 0.0)
    snap("held")
    side = lift.clone()
    side[:, 1] += torch.where(obj_b.p[:, 1] > 0, -0.15, 0.15)
    log["speed"] = []
    log["phase"] = "side"
    move(lift, side, step_lim * hz, q_t, 0.0)  # 0.25 m/s, the SafetyEnvelope speed limit (16.7 mm per step)
    side_speeds = torch.stack(log["speed"])  # (steps, n) measured tool speed during the sideways move
    snap("moved")
    log["phase"] = "settle"
    for _ in range(int(1.0 * hz)):
        act(side, q_t, 0.0)
    snap("settled")

    def dpos(a, b):
        return torch.linalg.norm(phases[b][0] - phases[a][0], dim=1)

    def drot(a, b):
        d = torch.abs((phases[a][1] * phases[b][1]).sum(-1)).clamp(max=1.0)
        return torch.rad2deg(2 * torch.acos(d))

    # Slip: the object's pose in the tool frame, taken after the grip has closed
    # (object still on the table), may not change by more than SLIP_MAX_M / SLIP_MAX_DEG at any later snapshot
    later = ("lifted", "held", "moved", "settled")
    slip = torch.stack([dpos("closed", b) for b in later]).max(0).values
    slip_rot = torch.stack([drot("closed", b) for b in later]).max(0).values
    grasped = u.agent.is_grasping(u.obj)
    obj_z = (T_base_inv * u.obj.pose).p[:, 2] - TABLE_Z_BASE
    lifted = obj_z > (0.15 + GT.CUBE_HALF if kind == "cube" else 0.15 + GT.CYL_HALF_LENGTH) - 0.03
    success = grasped & lifted & (slip <= SLIP_MAX_M) & (slip_rot <= SLIP_MAX_DEG)
    return {
        "success": success.cpu(),
        "grasped_at_end": grasped.cpu(),
        "lifted": lifted.cpu(),
        "slip_mm": (slip * 1000).cpu(),
        "slip_deg": slip_rot.cpu(),
        "slip_lift_mm": (dpos("closed", "lifted") * 1000).cpu(),
        "slip_hold_mm": (dpos("lifted", "held") * 1000).cpu(),
        "slip_move_mm": (dpos("held", "moved") * 1000).cpu(),
        "slip_settle_mm": (dpos("moved", "settled") * 1000).cpu(),
        "slip_move_deg": drot("held", "moved").cpu(),
        "phi_deg": torch.rad2deg(phi).cpu(),
        "obj_x_base": obj_b.p[:, 0].cpu(),
        "obj_y_base": obj_b.p[:, 1].cpu(),
        "peak_side_speed_mps": side_speeds.max(0).values,
        "width_at_end_mm": (u.agent.gripper_width * 1000).cpu(),
    }


def summarise_c(res: dict, n: int) -> dict:
    s = res["success"].numpy()

    def stats(k):
        x = res[k].float().numpy()
        return {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(x.max())}

    slipped = (res["slip_mm"] > SLIP_MAX_M * 1000) | (res["slip_deg"] > SLIP_MAX_DEG)
    return {
        "n": int(n),
        "success_rate": float(s.mean()),
        "grasped_at_end": float(res["grasped_at_end"].float().mean()),
        "lifted": float(res["lifted"].float().mean()),
        "failures": {
            "not_grasped_at_end": int((~res["grasped_at_end"]).sum()),
            "not_lifted": int((~res["lifted"]).sum()),
            "slipped": int(slipped.sum()),
        },
        "failed_indices": [int(i) for i in np.flatnonzero(~s)][:50],
        "slip_limits": {"mm": SLIP_MAX_M * 1000, "deg": SLIP_MAX_DEG},
        "slip_mm": stats("slip_mm"),
        "slip_deg": stats("slip_deg"),
        "slip_phase_mm": {k: stats(k) for k in ("slip_lift_mm", "slip_hold_mm", "slip_move_mm", "slip_settle_mm")},
        "slip_move_deg": stats("slip_move_deg"),
        "peak_sideways_tool_speed_mps": stats("peak_side_speed_mps"),
        "width_at_end_mm": stats("width_at_end_mm"),
        "pass": bool(s.mean() >= 0.95),
    }


def part_c(backend: str, gpu_envs: int) -> dict:
    """100 sequential trials per object on the CPU backend, or gpu_envs parallel environments on the GPU."""
    out = {}
    for kind in ("cube", "cylinder"):
        t0 = time.time()
        if backend == "physx_cpu":
            env = make_env(object_kind=kind, backend="physx_cpu")
            acc = {}
            for i in range(100):
                env.reset(seed=i)
                r = grasp_trial_batch(env, kind)
                for k, v in r.items():
                    acc.setdefault(k, []).append(v.reshape(-1).cpu())
            env.close()
            acc = {k: torch.cat(v) for k, v in acc.items()}
            n = 100
        else:
            require_gpu_memory(6.0)
            env = make_env(object_kind=kind, backend="physx_cuda", num_envs=gpu_envs)
            env.reset(seed=list(range(gpu_envs)))
            r = grasp_trial_batch(env, kind)
            env.close()
            acc = {k: v.reshape(-1).cpu() for k, v in r.items()}
            n = gpu_envs
        out[kind] = summarise_c(acc, n) | {"wall_s": time.time() - t0}
        print(backend, kind, json.dumps(out[kind], indent=1), flush=True)
    out["pass"] = bool(out["cube"]["pass"] and out["cylinder"]["pass"])
    return out


# ------------------------------------------------------------------------------------------------ (d)
def step_metrics(traj: np.ndarray, start: np.ndarray, target: np.ndarray, sim_dt: float, ctrl_dt: float) -> dict:
    """traj: (T, 3) tool positions after every physics sub-step since the step command."""
    d = target - start
    L = np.linalg.norm(d)
    u_dir = d / L
    s = (traj - start) @ u_dir / L  # normalised progress along the step
    err = np.linalg.norm(traj - target, axis=1)
    t = (np.arange(len(traj)) + 1) * sim_dt
    outside = np.where(err > 0.002)[0]
    settle = float(t[outside[-1]]) if len(outside) else 0.0
    overshoot = float(max(0.0, s.max() - 1.0) * 100)
    # first-order fit y = 1 - exp(-t / tau) on the normalised progress (least squares over a grid)
    taus = np.linspace(0.005, 0.5, 1000)
    sse = [np.sum((s - (1 - np.exp(-t / tau))) ** 2) for tau in taus]
    tau = float(taus[int(np.argmin(sse))])
    t63 = float(t[np.argmax(s >= 1 - np.exp(-1))]) if (s >= 1 - np.exp(-1)).any() else float("nan")
    # first order plus dead time: y = 1 - exp(-(t - L) / tau) for t > L
    best = (np.inf, 0.0, tau)
    for L in np.arange(0.0, 0.1001, sim_dt):
        for tt in taus[::4]:
            yy = np.where(t > L, 1 - np.exp(-np.clip(t - L, 0, None) / tt), 0.0)
            e = float(np.sum((s - yy) ** 2))
            if e < best[0]:
                best = (e, float(L), float(tt))
    # discrete first-order lag at the control rate: y[k] = 1 - (1 - alpha)^k on the control-step samples
    per = int(round(ctrl_dt / sim_dt))
    yk = s[per - 1 :: per]
    k = np.arange(1, len(yk) + 1)
    alphas = np.linspace(0.01, 1.0, 991)
    sse_k = [np.sum((yk - (1 - (1 - al) ** k)) ** 2) for al in alphas]
    alpha_k = float(alphas[int(np.argmin(sse_k))])
    return {"settle_s": settle, "overshoot_pct": overshoot, "tau_fit_s": tau, "t63_s": t63,
            "fopdt_dead_time_s": best[1], "fopdt_tau_s": best[2],
            "alpha_per_control_step_from_tau": float(1 - np.exp(-ctrl_dt / tau)),
            "alpha_per_control_step_fit": alpha_k,
            "progress_after_1_2_3_control_steps": [float(x) for x in yk[:3]],
            "final_err_mm": float(err[-1] * 1000),
            "pass": settle < 0.5 and overshoot < 5.0}


RAMP_SPEEDS = (0.05, 0.10, 0.15, 0.20, 0.25)


def ramp_leads(env) -> dict:
    """Measured, without a pass criterion. The bridge's SafeRobot clips each command to within min(0.03 m, 0.25 m/s * dt) of the
    MEASURED tool pose (bridge/core/interface.py send_target -> SafetyEnvelope.apply). For a target moving at
    constant speed v along a tool axis, measure the lead |command_k - measured_k| at the moment command k is
    sent (steady state, after 8 steps), as a function of v, from the home pose."""
    u = env.unwrapped
    hz = C.control_hz()
    lim, _ = C.safety_step_limits()
    out = {"limit_mm": lim * 1000, "rows": []}
    for axis in range(3):
        for v in RAMP_SPEEDS:
            env.reset(seed=100)
            st = u.robot_state_bridge()["tcp_pose"][0].cpu().numpy()
            for _ in range(10):
                env.step(np.concatenate([st[:3], st[3:], [0.1]]).astype(np.float32))
            st = u.robot_state_bridge()["tcp_pose"][0].cpu().numpy()
            R = u.agent.tcp_pose_base.to_transformation_matrix()[0, :3, :3].cpu().numpy()
            sign = -1.0 if axis == 2 else 1.0  # tool z points down at home: move up, away from the table
            leads = []
            n = int(round(0.10 / (v / hz)))  # a 10 cm ramp
            for k in range(1, n + 1):
                cmd = st[:3] + sign * R[:, axis] * v * k / hz
                meas = u.robot_state_bridge()["tcp_pose"][0, :3].cpu().numpy()
                leads.append(float(np.linalg.norm(cmd - meas)))
                env.step(np.concatenate([cmd, st[3:], [0.1]]).astype(np.float32))
            steady = leads[8:] if len(leads) > 10 else leads[-2:]
            out["rows"].append({"tool_axis": "xyz"[axis], "speed_mps": v, "lead_mm_steady": float(np.mean(steady) * 1000),
                                "lead_mm_max": float(np.max(leads) * 1000),
                                "alpha_from_lead": float(v / hz / np.mean(steady)),
                                "within_limit": bool(np.max(leads) <= lim + 1e-9)})
    ok = [r["speed_mps"] for r in out["rows"]]
    out["max_speed_within_limit_all_axes_mps"] = max(
        [v for v in RAMP_SPEEDS if all(r["within_limit"] for r in out["rows"] if r["speed_mps"] == v)], default=0.0)
    return out


def part_d(backend="physx_cpu") -> dict:
    env = make_env(object_kind="none", backend=backend, record_substeps=True)
    u = env.unwrapped
    hz = C.control_hz()
    rows = []
    rng = np.random.default_rng(0)
    starts = [None] + [rng.uniform([-0.12, -0.15, 0.0], [0.12, 0.15, 0.15]) for _ in range(4)]
    for si, off in enumerate(starts):
        env.reset(seed=si)
        st = u.robot_state_bridge()["tcp_pose"][0].cpu().numpy()
        p0 = st[:3] + (off if off is not None else 0.0)
        q0 = st[3:]
        # go to the start pose slowly and settle
        for k in range(1, 31):
            a = np.concatenate([st[:3] + (p0 - st[:3]) * min(1.0, k / 20), q0, [0.1]]).astype(np.float32)
            env.step(a)
        start = u.robot_state_bridge()["tcp_pose"][0, :3].cpu().numpy()
        R = u.agent.tcp_pose_base.to_transformation_matrix()[0, :3, :3].cpu().numpy()
        for axis in range(3):
            for sign in (1, -1):
                # back to start and settle
                for _ in range(15):
                    env.step(np.concatenate([p0, q0, [0.1]]).astype(np.float32))
                start = u.robot_state_bridge()["tcp_pose"][0, :3].cpu().numpy()
                target = start + sign * 0.05 * R[:, axis]
                u.substep_log = []
                for _ in range(int(1.5 * hz)):
                    env.step(np.concatenate([target, q0, [0.1]]).astype(np.float32))
                traj = torch.stack(u.substep_log)[:, 0, :3].cpu().numpy()
                m = step_metrics(traj, start, target, 1.0 / C.sim_freq(), 1.0 / hz)
                rows.append({"start": si, "tool_axis": "xyz"[axis], "sign": sign} | m)
    ramps = ramp_leads(env)
    env.close()
    arr = lambda k: np.array([r[k] for r in rows])
    return {
        "ramp": ramps,
        "backend": backend,
        "n_steps": len(rows),
        "settle_s_max": float(arr("settle_s").max()),
        "settle_s_median": float(np.median(arr("settle_s"))),
        "overshoot_pct_max": float(arr("overshoot_pct").max()),
        "tau_fit_ms_median": float(np.median(arr("tau_fit_s")) * 1000),
        "tau_fit_ms_range": [float(arr("tau_fit_s").min() * 1000), float(arr("tau_fit_s").max() * 1000)],
        "t63_ms_median": float(np.nanmedian(arr("t63_s")) * 1000),
        "fopdt_dead_time_ms_median": float(np.median(arr("fopdt_dead_time_s")) * 1000),
        "fopdt_tau_ms_median": float(np.median(arr("fopdt_tau_s")) * 1000),
        "alpha_per_control_step_fit_median": float(np.median(arr("alpha_per_control_step_fit"))),
        "alpha_per_control_step_fit_range": [float(arr("alpha_per_control_step_fit").min()), float(arr("alpha_per_control_step_fit").max())],
        "alpha_per_control_step_from_tau_median": float(np.median(arr("alpha_per_control_step_from_tau"))),
        "final_err_mm_max": float(arr("final_err_mm").max()),
        "rows": rows,
        "pass": bool(all(r["pass"] for r in rows)),
    }


def save(key: str, value) -> None:
    path = OUT / "robot_checks.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    res[key] = value
    path.write_text(json.dumps(res, indent=1, default=float))


def verdicts() -> dict:
    res = json.loads((OUT / "robot_checks.json").read_text())
    v = {}
    if "a" in res:
        v["a"] = res["a"]["pass"]
    if "b" in res:
        v["b"] = res["b"]["pass"]
    if "c_cpu" in res and "c_gpu" in res:
        v["c"] = res["c_cpu"]["pass"] and res["c_gpu"]["pass"]
    if "d_cpu" in res and "d_gpu" in res:
        v["d"] = res["d_cpu"]["pass"] and res["d_gpu"]["pass"]
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="abcd")
    ap.add_argument("--backend", choices=["cpu", "gpu", "both"], default="both",
                    help="a and b run on the CPU backend; c and d on the one given (both = one process each)")
    ap.add_argument("--gpu_envs", type=int, default=1024)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.backend == "both":
        # SAPIEN: GPU PhysX can only be enabled in a process that has not used CPU PhysX, so each backend runs
        # in its own process.
        import subprocess
        import sys

        # git state at start: the code that runs, not later edits to the tree
        git_head = os.popen("git rev-parse HEAD").read().strip()
        dirty_files = len(os.popen("git status --porcelain").read().splitlines())
        for be in ("cpu", "gpu"):
            parts = a.parts if be == "cpu" else "".join(p for p in a.parts if p in "cd")
            if parts:
                subprocess.run([sys.executable, __file__, "--parts", parts, "--backend", be,
                                "--gpu_envs", str(a.gpu_envs)], check=True)
        save("meta", {"git_head": git_head, "dirty_files": dirty_files, "git_read": "at start",
                      "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "control_hz": C.control_hz(),
                      "sim_freq": C.sim_freq(), "gpu_envs": a.gpu_envs})
        for k, ok in verdicts().items():
            print(f"robot check ({k}):", "PASS" if ok else "FAIL")
        return
    backend = "physx_cpu" if a.backend == "cpu" else "physx_cuda"
    if a.backend == "cpu" and "a" in a.parts:
        r = part_a()
        save("a", r)
        print("robot check (a)", json.dumps({k: v for k, v in r.items() if k != "joints"}, indent=1), flush=True)
    if a.backend == "cpu" and "b" in a.parts:
        r = part_b()
        save("b", r)
        print("robot check (b)", json.dumps(r, indent=1), flush=True)
    if "d" in a.parts:
        if backend == "physx_cuda":
            require_gpu_memory(4.0)
        r = part_d(backend)
        save(f"d_{a.backend}", r)
        print(f"robot check (d) {a.backend}", json.dumps({k: v for k, v in r.items() if k != "rows"}, indent=1), flush=True)
    if "c" in a.parts:
        r = part_c(backend, a.gpu_envs)
        save(f"c_{a.backend}", r)


if __name__ == "__main__":
    main()
