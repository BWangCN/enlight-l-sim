"""Checks of the arm-swap cell with the contact-force limit.

    python -m datagen.armswap.check_cell --part a|b

(a) Press test, both robots (Enlight: pd_ee_pose targets; Franka: droid_joint_position targets from the Franka IK of the
    same tool targets), gripper closed, tool pointing down. Two surfaces in ArmSwapPutInBowl-v1 (seed 30000000):
      table  a free table point, x_F = 0.60 m and 0.20 m beside the bowl's centre (on the side away from the object);
      rim    the bowl's rim, at the rim point nearest to the virtual Franka's base axis (towards -x).
    The tool goes to 5 cm above the surface (slowly) and settles; then its target moves at task speed (V_CMD_MAX =
    0.15 m/s, the analytical generator's tool speed) to 5 cm INTO the surface and stays there for 2 s. Logged at
    every physics sub-step: the contact force the scene exerts on the robot (force_limit.py) and the bowl's speed.
    Pass: steady force (mean over the last 1 s) <= CONTACT_FORCE_LIMIT_N for every robot and surface, and the bowl's
    speed <= 1 m/s at every sub-step. The first-impact peak (max over the run) is reported separately.
(b) Free-space tracking of the Enlight with the limit on, the step-response protocol of datagen/scripts/check_robot.py
    (part d, step_metrics): 5 cm steps of the pd_ee_pose target along each tool axis, both signs, from 5 start poses:
    the cell's start pose and 4 offsets drawn from U([-0.10, 0.10] x [-0.10, 0.10] x [-0.10, 0.0]) m (pedestal cell:
    [-0.12, 0.12] x [-0.15, 0.15] x [0, 0.15] around its home pose, which this cell does not reach at its top,
    reach_maps.py).
    Pass: the median and max settle time, the median alpha per control step and the median time constant each within
    10% of the pedestal cell's values ($DG_LOGS/robot_checks/robot_checks.json, d_cpu: settle max 0.200 s, median
    0.183 s; alpha 0.651; tau 66.4 ms); overshoot reported (pedestal cell: max 0.016%).
Writes $DATA_ROOT/eval/armswap/check_cell.json (the generator's check in this cell is datagen/armswap/expert.py).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib

import numpy as np

DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])
OUT = DATA_ROOT / "eval/armswap/check_cell.json"
V_TASK = 0.15
SEED = 30000000


def make(robot: str, mode: str):
    import gymnasium as gym

    import datagen.armswap.tasks  # noqa: F401

    return gym.make("ArmSwapPutInBowl-v1", robot=robot, obs_mode="none", control_mode=mode, sim_backend="cpu",
                    sensor_configs=dict(shader_pack="default"))


class Commander:
    """Tool-pose targets (world frame, 4x4) -> actions of either robot, gripper closed."""

    def __init__(self, env, robot):
        from bridge.adapters.franka import panda_tool_chain

        from datagen.armswap import cell

        self.env, self.robot, self.u = env, robot, env.unwrapped
        self.cell = cell
        self.chain = panda_tool_chain(cell.alignment().T_link8_gc) if robot == "franka" else None
        self.q = None

    def action(self, T_world: np.ndarray) -> np.ndarray:
        from scipy.spatial.transform import Rotation as R

        if self.robot == "enlight":
            Tb = np.linalg.inv(self.u.agent.base_link.pose.to_transformation_matrix()[0].double().numpy()) @ T_world
            q = R.from_matrix(Tb[:3, :3]).as_quat()  # xyzw
            return np.r_[Tb[:3, 3], q[3], q[:3], 0.0].astype(np.float32)
        TF = T_world.copy()
        TF[:3, 3] -= self.cell.franka_base_world()
        seed = self.u.agent.arm_qpos[0].double().numpy() if self.q is None else self.q
        q, ok, pe, re = self.chain.ik(TF[None], seed[None], max_iters=200)
        self.q = q[0]
        return np.r_[q[0], 1.0].astype(np.float32)

    def step(self, T_world):
        self.env.step(self.action(T_world))


def press(robot: str, surface: str) -> dict:
    from datagen.armswap import cell

    env = make(robot, "pd_ee_pose" if robot == "enlight" else "droid_joint_position")
    env.reset(seed=SEED)
    u = env.unwrapped
    cmd = Commander(env, robot)
    bp = u.bowl.pose.p[0].double().numpy()
    op = u.obj.pose.p[0].double().numpy()
    rim_z = float(bp[2] - u.bowl_rest_z + u.bowl_height)
    if surface == "table":
        side = -1.0 if op[1] > bp[1] else 1.0
        p = np.array([cell.franka_base_world()[0] + 0.60, bp[1] + side * 0.20, 0.0])
        z_s = 0.0
    else:
        p = np.array([bp[0] - u.bowl_radius + 0.004, bp[1], rim_z])
        z_s = rim_z
    T0 = u.agent.tcp_pose.to_transformation_matrix()[0].double().numpy()
    R = cell.down_pose([0, 0, 0], -np.pi / 2)[:3, :3]
    # close the gripper, then go to 5 cm above the surface point at 0.1 m/s, settle 1 s
    above = np.eye(4)
    above[:3, :3] = R
    above[:3, 3] = [p[0], p[1], z_s + 0.05]
    start = T0[:3, 3]
    n = int(np.ceil(np.linalg.norm(above[:3, 3] - start) / (0.10 / 15))) + 1
    for k in range(1, n + 1):
        T = above.copy()
        T[:3, 3] = start + (above[:3, 3] - start) * k / n
        cmd.step(T)
    for _ in range(15):
        cmd.step(above)
    # target down at task speed to 5 cm into the surface, hold 2 s; log every sub-step
    u.substep_log = []
    n = int(np.ceil(0.10 / (V_TASK / 15)))
    for k in range(1, n + 1):
        T = above.copy()
        T[2, 3] = z_s + 0.05 - 0.10 * k / n
        cmd.step(T)
    n_move = len(u.substep_log)
    for _ in range(30):
        cmd.step(T)
    log = u.substep_log
    u.substep_log = None
    f = np.array([r["force"] for r in log])
    per_s = 120
    steady = f[-per_s:]
    out = {"robot": robot, "surface": surface, "point_world": p.tolist(), "surface_z": z_s,
           "peak_force_n": float(f.max()), "peak_at_s": float(np.argmax(f) / per_s),
           "steady_force_mean_n": float(steady.mean()), "steady_force_max_n": float(steady.max()),
           "tool_z_final_mm_rel_surface": float(1000 * (log[-1]["tcp"][2] - z_s)),
           "limit_offset_final_mm": float(1000 * log[-1]["offset"]), "n_substeps": len(log), "n_substeps_target_moving": n_move,
           "force_trace_n": f[::4].round(2).tolist()}
    if surface == "rim" or True:
        out["bowl_speed_max_mps"] = float(max(r.get("bowl_speed", 0.0) for r in log))
        out["bowl_displacement_mm"] = float(1000 * np.linalg.norm(u.bowl.pose.p[0].double().numpy()[:2] - bp[:2]))
    env.close()
    return out


def part_a() -> dict:
    from datagen.armswap.force_limit import CONTACT_FORCE_LIMIT_N

    rows = [press(r, s) for r in ("enlight", "franka") for s in ("table", "rim")]
    for r in rows:
        print(json.dumps({k: v for k, v in r.items() if k != "force_trace_n"}), flush=True)
    ok = all(r["steady_force_mean_n"] <= CONTACT_FORCE_LIMIT_N and r["bowl_speed_max_mps"] <= 1.0 for r in rows)
    return {"rows": rows, "limit_n": CONTACT_FORCE_LIMIT_N, "pass": bool(ok)}


def part_b() -> dict:
    import torch

    from datagen import config as C
    from datagen.scripts.check_robot import step_metrics

    env = make("enlight", "pd_ee_pose")
    u = env.unwrapped
    hz = C.control_hz()
    rng = np.random.default_rng(0)
    starts = [np.zeros(3)] + [rng.uniform([-0.10, -0.10, -0.10], [0.10, 0.10, 0.0]) for _ in range(4)]
    rows = []
    for si, off in enumerate(starts):
        env.reset(seed=si)
        st = u.robot_state_bridge()["tcp_pose"][0].cpu().numpy()
        p0, q0 = st[:3] + off, st[3:]
        for k in range(1, 31):
            env.step(np.concatenate([st[:3] + (p0 - st[:3]) * min(1.0, k / 20), q0, [0.085]]).astype(np.float32))
        R = u.agent.tcp_pose_base.to_transformation_matrix()[0, :3, :3].cpu().numpy()
        for axis in range(3):
            for sign in (1, -1):
                for _ in range(15):
                    env.step(np.concatenate([p0, q0, [0.085]]).astype(np.float32))
                start = u.robot_state_bridge()["tcp_pose"][0, :3].cpu().numpy()
                target = start + sign * 0.05 * R[:, axis]
                u.substep_log = []
                for _ in range(int(1.5 * hz)):
                    env.step(np.concatenate([target, q0, [0.085]]).astype(np.float32))
                base = u.agent.base_link.pose.p[0].cpu().numpy()
                traj = np.array([r["tcp"] for r in u.substep_log]) - base
                fmax = max(r["force"] for r in u.substep_log)
                u.substep_log = None
                m = step_metrics(traj, start, target, 1.0 / C.sim_freq(), 1.0 / hz)
                rows.append({"start": si, "tool_axis": "xyz"[axis], "sign": sign, "max_contact_force_n": fmax} | m)
    env.close()
    arr = lambda k: np.array([r[k] for r in rows])
    pedestal = json.loads((pathlib.Path(os.environ["DG_LOGS"]) / "robot_checks/robot_checks.json").read_text())["d_cpu"]
    ref = {"settle_s_max": pedestal["settle_s_max"], "settle_s_median": pedestal["settle_s_median"],
           "alpha_per_control_step_fit_median": pedestal["alpha_per_control_step_fit_median"],
           "tau_fit_ms_median": pedestal["tau_fit_ms_median"], "overshoot_pct_max": pedestal["overshoot_pct_max"]}
    now = {"settle_s_max": float(arr("settle_s").max()), "settle_s_median": float(np.median(arr("settle_s"))),
           "alpha_per_control_step_fit_median": float(np.median(arr("alpha_per_control_step_fit"))),
           "tau_fit_ms_median": float(np.median(arr("tau_fit_s")) * 1000), "overshoot_pct_max": float(arr("overshoot_pct").max())}
    rel = {k: (now[k] - ref[k]) / ref[k] for k in ("settle_s_max", "settle_s_median", "alpha_per_control_step_fit_median", "tau_fit_ms_median")}
    return {"pedestal_cell": ref, "table_pad_with_limit": now, "relative_change": rel, "n_steps": len(rows),
            "max_contact_force_n": float(arr("max_contact_force_n").max()), "rows": rows,
            "pass": bool(all(abs(v) <= 0.10 for v in rel.values()))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="a")
    args = ap.parse_args()
    OUT.parent.mkdir(parents=True, exist_ok=True)

    def save(key, value):
        res = json.loads(OUT.read_text()) if OUT.exists() else {}
        res[key] = value
        OUT.write_text(json.dumps(res, indent=1))

    if "a" in args.part:
        save("a", part_a())
    if "b" in args.part:
        b = part_b()
        save("b", b)
        print(json.dumps({k: v for k, v in b.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
