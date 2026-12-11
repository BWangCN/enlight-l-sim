#!/usr/bin/env python3
"""Bowl-task diagnostic of a PPO evaluation: WHICH body leaves the work area in the episodes that eval_policy.py flags as `object_left_work_area`, and what
touched it just before it moved fast.

Why: eval_policy.py's flag compares the object with the BOWL (horizontal distance > 0.5 m, or the object more than
5 cm below the table top), so it cannot tell a thrown object from a thrown bowl.

Same checkpoint, environment, control mode, seeds and batch size as the evaluation, so every episode is the same
episode as there if the GPU simulation is deterministic; the script re-computes the evaluation's success_once and
flag per seed and reports how many agree with --eval-json.

Per episode (world frame, after the reset): the largest horizontal displacement of the object and of the bowl from
their reset positions, their lowest height, their peak speed (displacement per control step x CONTROL_HZ), and, for
the first step at which each body is faster than --fast m/s: the norm of the contact forces on it from the object
or the bowl, from the two finger tips, from the gripper base, from the other robot links and from the table, in
that step and in the step before; whether the object was grasped (the task's is_grasped) and the pad gap in the step
before.
Classes of the flagged episodes: `bowl_moved` (the bowl ends up more than 0.5 m from its reset position at some
step), `object_moved` (the same for the object), `object_below_table` (the object more than 5 cm below the table
top); an episode can be in several.
With --from-json, prints the summary of the rows of an existing output without simulating.
Usage: source env.sh && $DG_PY datagen/rl/diag_work_area.py --from-json $DG_LOGS/ppo/diag_work_area_bowl_L0_demo.json
       source env.sh && $DG_PY datagen/rl/diag_work_area.py --checkpoint runs/bowl_L0_ppo_demo/ckpt_126.pt \
           --eval-json $DG_LOGS/ppo/eval_bowl_L0_demo.json --out $DG_LOGS/ppo/diag_work_area_bowl_L0_demo.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import numpy as np
import torch

FAR_M = 0.5  # as eval_policy.py
BELOW_M = -0.05


def classify(row: dict) -> list[str]:
    """The classes of one episode's row (see the module docstring)."""
    out = []
    if row["bowl_disp_max_m"] > FAR_M:
        out.append("bowl_moved")
    if row["obj_disp_max_m"] > FAR_M:
        out.append("object_moved")
    if row["obj_z_min_m"] < BELOW_M:
        out.append("object_below_table")
    return out


def summarise(rows: list[dict], fast: float) -> dict:
    flagged = [r for r in rows if r["flag_left_work_area"]]
    classes: dict[str, int] = {}
    for r in flagged:
        key = "+".join(classify(r)) or "none"
        classes[key] = classes.get(key, 0) + 1
    n = len(rows)

    def frac(cond) -> float:
        return sum(1 for r in rows if cond(r)) / n if n else float("nan")

    def first_contacts(sel, body: str) -> dict:
        snaps = [r[f"{body}_fast"] for r in sel if r[f"{body}_fast"] is not None]
        if not snaps:
            return {"n": 0}
        keys = [k for k in snaps[0]["contact_N"]]
        res = {"n": len(snaps)}
        for k in keys:
            res[f"touching_{k}_frac"] = float(np.mean([s["contact_N"][k] > 1e-3 or s["contact_prev_N"][k] > 1e-3 for s in snaps]))
            res[f"{k}_N_median"] = float(np.median([max(s["contact_N"][k], s["contact_prev_N"][k]) for s in snaps]))
        res["object_grasped_before_frac"] = float(np.mean([s["grasped_prev"] for s in snaps]))
        res["pad_gap_before_mm_median"] = float(np.median([s["pad_gap_prev_mm"] for s in snaps]))
        res["speed_m_s_median"] = float(np.median([s["speed_m_s"] for s in snaps]))
        res["step_median"] = float(np.median([s["step"] for s in snaps]))
        return res

    unflagged = [r for r in rows if not r["flag_left_work_area"]]
    return {
        "n": n, "fast_m_s": fast,
        "flagged": len(flagged), "flagged_frac": len(flagged) / n if n else float("nan"),
        "flagged_classes": dict(sorted(classes.items(), key=lambda kv: -kv[1])),
        "flagged_with_bowl_moved": sum("bowl_moved" in classify(r) for r in flagged),
        "flagged_with_object_moved_or_below": sum(bool({"object_moved", "object_below_table"} & set(classify(r))) for r in flagged),
        "success_once_in_flagged": sum(r["success_once"] for r in flagged),
        "success_once_in_unflagged": sum(r["success_once"] for r in unflagged), "unflagged": len(unflagged),
        "success_once_frac_in_unflagged": sum(r["success_once"] for r in unflagged) / len(unflagged) if unflagged else float("nan"),
        "bowl_peak_speed_above_fast_frac": frac(lambda r: r["bowl_speed_max_m_s"] > fast),
        "object_peak_speed_above_fast_frac": frac(lambda r: r["obj_speed_max_m_s"] > fast),
        "bowl_peak_speed_m_s_quantiles": {q: float(np.quantile([r["bowl_speed_max_m_s"] for r in rows], q)) for q in (0.5, 0.9, 0.99)},
        "object_peak_speed_m_s_quantiles": {q: float(np.quantile([r["obj_speed_max_m_s"] for r in rows], q)) for q in (0.5, 0.9, 0.99)},
        "bowl_first_fast_in_flagged": first_contacts(flagged, "bowl"),
        "object_first_fast_in_flagged": first_contacts(flagged, "obj"),
        "bowl_first_fast_all": first_contacts(rows, "bowl"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-id", default="EnlightPutInBowl-v1")
    ap.add_argument("--checkpoint", default=None, help="required unless --from-json")
    ap.add_argument("--env-kwargs-json", default='{"level": "L0", "reward_version": 2}')
    ap.add_argument("--control-mode", default="pd_ee_delta_pose_envelope")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--num-envs", type=int, default=1000)
    ap.add_argument("--seed0", type=int, default=10_000_000)
    ap.add_argument("--fast", type=float, default=1.0, help="m/s; the SafetyEnvelope caps the tool at 0.25 m/s")
    ap.add_argument("--eval-json", default=None, help="eval_policy.py output on the same seeds, to compare flags")
    ap.add_argument("--out", default=None, help="required unless --from-json")
    ap.add_argument("--from-json", default=None, help="print the summary of an existing output's rows; no simulation")
    args = ap.parse_args()
    if args.from_json:
        d = json.loads(pathlib.Path(args.from_json).read_text())
        print(json.dumps({"from": args.from_json, "checkpoint": d["checkpoint"], "seeds": d["seeds"],
                          "summary": summarise(d["rows"], args.fast)}, indent=1))
        return
    if not (args.checkpoint and args.out):
        ap.error("--checkpoint and --out are required")

    import gymnasium as gym

    import mani_skill.envs  # noqa: F401

    import datagen.tasks  # noqa: F401
    from datagen.rl.ppo import Agent
    from mani_skill.utils import gym_utils
    from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

    kw = dict(obs_mode="state", control_mode=args.control_mode, sim_backend="physx_cuda")
    kw.update(json.loads(args.env_kwargs_json))
    env = gym.make(args.env_id, num_envs=args.num_envs, **kw)
    env = ManiSkillVectorEnv(env, args.num_envs, auto_reset=False, ignore_terminations=True, record_metrics=True)
    T = gym_utils.find_max_episode_steps_value(env._env)
    u = env.unwrapped
    hz = float(u.control_freq)
    device = torch.device("cuda")
    agent = Agent(env).to(device)
    agent.load_state_dict(torch.load(args.checkpoint, map_location=device))
    agent.eval()

    def force(x, y) -> torch.Tensor:
        return torch.linalg.norm(u.scene.get_pairwise_contact_forces(x, y), dim=1).to(device)

    def contacts(body, other) -> dict[str, torch.Tensor]:
        # u.agent and u.table_scene are rebuilt by every reset with reconfigure=True: read them from u each time
        a = u.agent
        others = [l for l in a.robot.get_links() if l.name not in ("left_finger_tip", "right_finger_tip", "grav_base_link")]
        return {"other_body": force(body, other),
                "finger_tips": force(a.finger1_link, body) + force(a.finger2_link, body),
                "gripper_base": force(a.gripper_base, body),
                "other_robot_links": sum(force(l, body) for l in others),
                "table": force(body, u.table_scene.table)}

    rows = []
    t0 = time.time()
    for k in range(int(math.ceil(args.n / args.num_envs))):
        seeds = [args.seed0 + k * args.num_envs + i for i in range(args.num_envs)]
        obs, _ = env.reset(seed=seeds, options=dict(reconfigure=True))
        op0, bp0 = u.obj.pose.p.clone().to(device), u.bowl.pose.p.clone().to(device)
        prev = {"obj": op0.clone(), "bowl": bp0.clone()}
        stats = {b: {"disp": torch.zeros(args.num_envs, device=device), "zmin": prev[b][:, 2].clone(),
                     "vmax": torch.zeros(args.num_envs, device=device)} for b in ("obj", "bowl")}
        snap: dict[str, list] = {"obj": [None] * args.num_envs, "bowl": [None] * args.num_envs}
        c_prev = {"obj": contacts(u.obj, u.bowl), "bowl": contacts(u.bowl, u.obj)}
        grasp_prev = torch.zeros(args.num_envs, dtype=torch.bool, device=device)
        gap_prev = u.agent.gripper_width.to(device)
        succ_once = torch.zeros(args.num_envs, dtype=torch.bool, device=device)
        flag = torch.zeros(args.num_envs, dtype=torch.bool, device=device)
        for t in range(T):
            with torch.no_grad():
                obs, _, _, _, info = env.step(agent.get_action(obs, deterministic=True))
            now = {"obj": u.obj.pose.p.to(device), "bowl": u.bowl.pose.p.to(device)}
            c_now = {"obj": contacts(u.obj, u.bowl), "bowl": contacts(u.bowl, u.obj)}
            for b, p0 in (("obj", op0), ("bowl", bp0)):
                st = stats[b]
                st["disp"] = torch.maximum(st["disp"], torch.linalg.norm(now[b][:, :2] - p0[:, :2], dim=1))
                st["zmin"] = torch.minimum(st["zmin"], now[b][:, 2])
                v = torch.linalg.norm(now[b] - prev[b], dim=1) * hz
                st["vmax"] = torch.maximum(st["vmax"], v)
                for i in torch.nonzero(v > args.fast).reshape(-1).tolist():
                    if snap[b][i] is None:
                        snap[b][i] = {"step": t + 1, "speed_m_s": float(v[i]),
                                      "contact_N": {key: float(x[i]) for key, x in c_now[b].items()},
                                      "contact_prev_N": {key: float(x[i]) for key, x in c_prev[b].items()},
                                      "grasped_prev": bool(grasp_prev[i]), "pad_gap_prev_mm": float(gap_prev[i]) * 1000}
            op, bp = now["obj"], now["bowl"]
            flag |= (torch.linalg.norm(op[:, :2] - bp[:, :2], dim=1) > FAR_M) | (op[:, 2] < BELOW_M)
            succ_once |= info["success"].to(device).bool()
            grasp_prev = info["is_grasped"].to(device).bool()
            gap_prev = u.agent.gripper_width.to(device)
            prev, c_prev = {b: x.clone() for b, x in now.items()}, c_now
        for i in range(args.num_envs):
            if len(rows) >= args.n:
                break
            rows.append({"seed": seeds[i], "success_once": bool(succ_once[i]), "flag_left_work_area": bool(flag[i]),
                         "obj_disp_max_m": float(stats["obj"]["disp"][i]), "bowl_disp_max_m": float(stats["bowl"]["disp"][i]),
                         "obj_z_min_m": float(stats["obj"]["zmin"][i]), "bowl_z_min_m": float(stats["bowl"]["zmin"][i]),
                         "obj_speed_max_m_s": float(stats["obj"]["vmax"][i]), "bowl_speed_max_m_s": float(stats["bowl"]["vmax"][i]),
                         "obj_fast": snap["obj"][i], "bowl_fast": snap["bowl"][i]})
        print(f"round {k}: flagged {flag.float().mean():.4f}, success_once {succ_once.float().mean():.4f}", flush=True)
    out = {"env_id": args.env_id, "env_kwargs": json.loads(args.env_kwargs_json), "checkpoint": args.checkpoint,
           "control_mode": args.control_mode, "seeds": [rows[0]["seed"], rows[-1]["seed"]], "control_hz": hz,
           "wall_s": round(time.time() - t0, 1)}
    try:
        out["bowl_mass_kg"] = float(u.bowl.mass[0]) if hasattr(u.bowl.mass, "__getitem__") else float(u.bowl.mass)
        out["object_mass_kg"] = float(u.obj.mass[0]) if hasattr(u.obj.mass, "__getitem__") else float(u.obj.mass)
    except Exception as e:  # noqa: BLE001  (masses are informational)
        out["mass_error"] = repr(e)
    out["summary"] = summarise(rows, args.fast)
    if args.eval_json:
        ev = {r["seed"]: r for r in json.loads(pathlib.Path(args.eval_json).read_text())["rows"]}
        same = [r for r in rows if r["seed"] in ev]
        out["agreement_with_eval"] = {
            "n": len(same),
            "success_once_equal": sum(r["success_once"] == ev[r["seed"]]["success_once"] for r in same),
            "flag_equal": sum(r["flag_left_work_area"] == ev[r["seed"]]["ever"].get("object_left_work_area") for r in same)}
    out["rows"] = rows
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
