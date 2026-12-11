"""Checks of the simulated DROID robot of the arm-swap task.

    python -m datagen.armswap.check_droid_robot [--part a|b|gripper|all]

(a) Forward kinematics of the simulated agent (panda_link8 and the grasp centre, from the articulation's link poses)
    against the bridge's Franka chain (bridge.adapters.franka.panda_flange_chain), 1,000 joint vectors drawn uniformly
    inside the Panda's limits (seed 0). Pass: max position error <= 0.1 mm (and rotation reported).
(b) Free-space replay of droid_100's recorded joint-velocity commands, with the replay metric of the virtual Franka:
    start at the recorded q[t0] (t0 >= 1), apply the next h
    recorded actions (the action recorded at t-1 drives t -> t+1), compare the grasp centre (FK(q) . T_link8_gc of
    profile table_pad, 0.1564 m) with the recorded one at t0 + h; horizons 1, 8, 16, 45 and the whole episode (from
    t0 = 1); median and 90th percentile in mm over all windows of the 100 episodes.
    Windows: every 15th step (t0 = 1, 16, 31, ...; the simulation costs about 2 ms per step), the same windows for
    every row. Rows: the simulated agent (ManiSkill Empty-v1 scene, the base 1.5 m above its ground plane, mode
    droid_joint_velocity; the start state
    sets the joints to q[t0], their velocities to (q[t0] - q[t0-1]) x 15 Hz and the response model's previous step
    (measured and filter state) to q[t0] - q[t0-1]); the bridge's franka_response update (the reference of the check); the momentum model
    and the momentum + dead band + offset model (datagen/configs/armswap_droid_response.yaml) computed directly (the
    agent's controller emulates the one the yaml selects); zero motion. franka_response is also evaluated on
    every t0 to show that the subsample does not change its numbers.
    Pass: the agent's median AND 90th percentile at every horizon are at most franka_response's.
gripper: DROID's gripper speed on droid_100 (the largest per-step change of the observed gripper position after each
    command change), which sets the simulated Robotiq's speed.
Writes $DATA_ROOT/eval/armswap/check_droid_robot.json.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

import numpy as np

DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])
OUT = DATA_ROOT / "eval/armswap/check_droid_robot.json"
HORIZONS = [1, 8, 16, 45]
STRIDE = 15


def make_env():
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401

    from datagen import config as C
    from datagen.armswap import franka_robotiq  # noqa: F401  (registers the agent)

    env = gym.make("Empty-v1", robot_uids="panda_robotiq_droid", control_mode="droid_joint_velocity", sim_backend="cpu",
                   sim_config=dict(sim_freq=C.sim_freq(), control_freq=C.control_hz(),
                                   scene_config=dict(solver_position_iterations=C.solver_position_iterations())))
    env.reset(seed=0)
    # free space: Empty-v1 has a ground plane at z = 0 under the robot's base; DROID's motions reach below the base
    # height (its table), so the base is raised 1.5 m above the ground
    import sapien

    env.unwrapped.agent.robot.set_root_pose(sapien.Pose(p=[0.0, 0.0, 1.5]))
    return env


def part_a(env) -> dict:
    import torch

    from bridge.adapters.franka import panda_flange_chain
    from datagen.armswap import franka_robotiq as FR, robotiq

    ag = env.unwrapped.agent
    ch = panda_flange_chain()
    rng = np.random.default_rng(0)
    Q = rng.uniform(ch.lower, ch.upper, size=(1000, 7))
    grip = FR.gripper_joint_qpos(robotiq.GAP_OPEN)
    pe, re, ge = [], [], []
    T_ref = ch.fk(Q)
    for q, Tr in zip(Q, T_ref):
        ag.robot.set_qpos(torch.tensor(np.r_[q, grip], dtype=torch.float32)[None])
        T = (ag.base_link.pose.inv() * ag.flange.pose).to_transformation_matrix()[0].double().numpy()
        Tg = (ag.base_link.pose.inv() * ag.tcp_pose).to_transformation_matrix()[0].double().numpy()
        pe.append(np.linalg.norm(T[:3, 3] - Tr[:3, 3]))
        c = (np.trace(T[:3, :3].T @ Tr[:3, :3]) - 1) / 2
        re.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
        ge.append(np.linalg.norm(Tg[:3, 3] - (Tr @ _T_gc())[:3, 3]))
    out = {"n": len(Q), "flange_pos_err_mm_max": 1000 * float(np.max(pe)), "flange_rot_err_deg_max": float(np.max(re)),
           "grasp_centre_pos_err_mm_max": 1000 * float(np.max(ge))}
    out["pass"] = bool(out["flange_pos_err_mm_max"] <= 0.1 and out["grasp_centre_pos_err_mm_max"] <= 0.1)
    return out


def _T_gc() -> np.ndarray:
    from bridge.adapters.alignment import Alignment

    return Alignment.load(profile="table_pad").T_link8_gc


def part_b(env, max_episodes: int | None = None) -> dict:
    import torch

    from bridge.adapters.franka import PANDA_Q_LOWER, PANDA_Q_UPPER, droid_joint_velocity_to_delta, panda_flange_chain
    from bridge.adapters.alignment import Alignment
    from bridge.policies import droid_data
    from datagen.armswap import franka_robotiq as FR, robotiq

    ag = env.unwrapped.agent
    ctrl = ag.controller.controllers["arm"]
    ch = panda_flange_chain()
    T_gc = _T_gc()
    gain = Alignment.load(profile="table_pad").virtual_franka["response_gain"]
    p = FR.response_params()
    a_m, b_m = np.asarray(p["momentum"]["a"]), np.asarray(p["momentum"]["b"])
    mb = {k: np.asarray(v, dtype=float) for k, v in p["momentum_bias"].items()}
    grip = FR.gripper_joint_qpos(robotiq.GAP_OPEN)
    eps = droid_data.all_episodes()[:max_episodes]

    def gc(q):
        return (ch.fk(np.atleast_2d(q)) @ T_gc)[:, :3, 3]

    rows = {k: {str(h): [] for h in HORIZONS + ["episode"]}
            for k in ("sim_agent", "franka_response", "momentum_model", "momentum_bias_model", "zero_motion")}
    every_t0 = {str(h): [] for h in HORIZONS}
    t_start = time.time()
    for ei, e in enumerate(eps):
        q, v = e.joint_position.astype(float), e.act_joint_velocity.astype(float)
        n = len(q)
        rec = gc(q)
        delta = droid_joint_velocity_to_delta(v)
        # franka_response on every t0 (all windows)
        for h in HORIZONS:
            for t0 in range(1, n - h):
                qv = q[t0].copy()
                for k in range(h):
                    qv = np.clip(qv + gain * delta[t0 - 1 + k], PANDA_Q_LOWER, PANDA_Q_UPPER)
                every_t0[str(h)].append(np.linalg.norm(gc(qv)[0] - rec[t0 + h]))
        starts = [(t0, min(max(HORIZONS), n - 1 - t0)) for t0 in range(1, n - 1, STRIDE)]
        starts.append((1, n - 2))  # whole episode
        for wi, (t0, H) in enumerate(starts):
            whole = wi == len(starts) - 1
            if H < 1:
                continue
            # simulated agent
            ag.robot.set_qpos(torch.tensor(np.r_[q[t0], grip], dtype=torch.float32)[None])
            qd = np.r_[(q[t0] - q[t0 - 1]) * 15.0, np.zeros(len(grip))]
            ag.robot.set_qvel(torch.tensor(qd, dtype=torch.float32)[None])
            ag.controller.reset()
            ctrl._q_last = torch.tensor(q[t0 - 1], dtype=torch.float32)[None]
            ctrl._dq_cmd = torch.tensor(q[t0] - q[t0 - 1], dtype=torch.float32)[None]
            ctrl._have_cmd[:] = True
            qs = [q[t0]]
            for k in range(H):
                env.step(np.r_[v[t0 - 1 + k], 0.0])
                qs.append(ag.arm_qpos[0].double().numpy().copy())
            qs = np.array(qs)
            # analytic rows
            qf, qm, qb = [q[t0].copy()], [q[t0].copy()], [q[t0].copy()]
            dq_prev = dq_prev_b = q[t0] - q[t0 - 1]
            for k in range(H):
                dk = delta[t0 - 1 + k]
                qf.append(np.clip(qf[-1] + gain * dk, PANDA_Q_LOWER, PANDA_Q_UPPER))
                dq = a_m * dq_prev + b_m * dk
                qm.append(np.clip(qm[-1] + dq, PANDA_Q_LOWER, PANDA_Q_UPPER))
                dq_prev = qm[-1] - qm[-2]
                dqb = mb["a"] * dq_prev_b + mb["b"] * np.sign(dk) * np.maximum(np.abs(dk) - mb["w"], 0.0) + mb["c"]
                qb.append(np.clip(qb[-1] + dqb, PANDA_Q_LOWER, PANDA_Q_UPPER))
                dq_prev_b = qb[-1] - qb[-2]
            qf, qm, qb = np.array(qf), np.array(qm), np.array(qb)
            hs = ["episode"] if whole else [h for h in HORIZONS if h <= H]
            for h in hs:
                k = H if h == "episode" else h
                ref = rec[t0 + k]
                rows["sim_agent"][str(h)].append(np.linalg.norm(gc(qs[k])[0] - ref))
                rows["franka_response"][str(h)].append(np.linalg.norm(gc(qf[k])[0] - ref))
                rows["momentum_model"][str(h)].append(np.linalg.norm(gc(qm[k])[0] - ref))
                rows["momentum_bias_model"][str(h)].append(np.linalg.norm(gc(qb[k])[0] - ref))
                rows["zero_motion"][str(h)].append(np.linalg.norm(rec[t0] - ref))
        if ei % 10 == 0:
            print(ei, round(time.time() - t_start, 1), flush=True)

    def stats(x):
        x = 1000 * np.asarray(x)
        return {"n": int(len(x)), "median_mm": float(np.median(x)), "p90_mm": float(np.percentile(x, 90))} if len(x) else None

    table = {k: {h: stats(x) for h, x in r.items()} for k, r in rows.items()}
    table["franka_response_every_t0"] = {h: stats(x) for h, x in every_t0.items()}
    ok = all(table["sim_agent"][h]["median_mm"] <= table["franka_response"][h]["median_mm"]
             and table["sim_agent"][h]["p90_mm"] <= table["franka_response"][h]["p90_mm"] for h in table["sim_agent"])
    return {"episodes": len(eps), "stride": STRIDE, "agent_response_model": ctrl.response_model, "table": table,
            "pass": bool(ok), "runtime_s": round(time.time() - t_start, 1)}


def gripper_speed() -> dict:
    from bridge.policies import droid_data

    close, open_ = [], []
    for ep in droid_data.all_episodes():
        g, cmd = ep.gripper_position, (ep.act_gripper_position > 0.5).astype(int)
        for t in np.nonzero(np.diff(cmd) != 0)[0] + 1:
            seg = g[t:t + 25]
            if len(seg) < 25:
                continue
            d = np.diff(seg)
            (close if cmd[t] == 1 else open_).append(float(d.max() if cmd[t] == 1 else -d.min()))
    return {"close_max_step_median": float(np.median(close)), "open_max_step_median": float(np.median(open_)),
            "n_close": len(close), "n_open": len(open_)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all")
    ap.add_argument("--max_episodes", type=int, default=None)
    args = ap.parse_args()
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    env = make_env()
    if args.part in ("a", "all"):
        res["a"] = part_a(env)
        print(json.dumps(res["a"]))
    if args.part in ("gripper", "all"):
        res["gripper_speed"] = gripper_speed()
        print(json.dumps(res["gripper_speed"]))
    if args.part in ("b", "all"):
        res["b"] = part_b(env, args.max_episodes)
        print(json.dumps(res["b"], indent=1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
