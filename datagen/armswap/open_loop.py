"""Open loop on the expert episodes of the arm-swap task: does the swap change what the model predicts?

    python -m datagen.armswap.open_loop prepare [--task bowl|drawer|all]         (simulator, ms3 env)
    python -m datagen.armswap.open_loop query --model pi05_droid --port 8000 [--task bowl|drawer|all]   (a server on 127.0.0.1)
    python -m datagen.armswap.open_loop evaluate                                  (writes open_loop.json)

Data: the 20 expert episodes per task (EXPERT_SEEDS 40000000-40000019, the analytical generator on the Enlight,
datagen/armswap/expert.py, the episodes swap_views.py uses). Query points: t = 0, 8, 16, ... while t + 8 <= the episode's last
state. At each, the recorded state is restored on the Enlight variant of the task and:
  - the joint angles sent = the ghost's: the Franka IK of the Enlight's actual tool pose (ghost.py, seeded with the
    previous query point's solution; the first with the Franka's start configuration), as the virtual Franka is after
    a resync (there is no virtual Franka in an expert episode);
  - the gripper position sent = the Grav's measured pad gap through the bridge's mapping (1 - gap / 0.085);
  - the instruction = the episode's instruction (tasks.INSTRUCTION through the task's instruction_text(0): bowl "put
    the <object> in the bowl" with the episode's object, drawer "close the drawer"), as in the closed-loop runs; stored
    per query point.
  - three image sets, both cameras: raw (Enlight visible), swapped (the ghost drawn instead), grey (uniform 128);
    the requests are built by the model's wrapper (resize with pad to 224 x 224).
Each returned chunk goes through the model's client post-processing (the first REPLAN_EVERY actions) and then through
the bridge's response model, no Enlight involved: a virtual Franka (bridge/adapters/virtual_franka.py, profile
table_pad, `franka_response`; joint targets in its absolute-target form) started at the joint angles sent; its grasp
centre (canonical TCP, Enlight base frame) after each step is the predicted tip path.
Compared with the expert's actual tip path (the Enlight's grasp centre at t+1 .. t+8, from the recorded states):
  cosine   between the step-8 displacements (predicted and expert, from the tip at t); windows where the expert moves
           less than MIN_MOVE_M in 8 steps are left out of the cosine (counted);
  dist8    distance between the predicted and the expert tip at step 8;
  gripper  agreement of the binarised gripper command (model: as the client binarises it; expert: its commanded pad
           gap through the bridge's mapping, binarised at 0.5) over the 8 steps.
References on the same windows: zero motion (tip stays; dist8 only, its cosine is undefined) and constant velocity (the
expert's tip velocity from t-1 to t, held for 8 steps; at t = 0 the window is left out of it). Gripper reference:
the gripper state at t held.
Per model, task and image set: mean cosine, median and p90 dist8, gripper agreement; paired bootstrap intervals over
episodes (the 20 seeds) for raw - swapped, swapped - grey and raw - grey.
Files: $DATA_ROOT/eval/armswap/open_loop/<task>_points.npz (prepare), <model>_<task>_responses.npz (query), and
$DATA_ROOT/eval/armswap/open_loop.json.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

import numpy as np

DATA_ROOT = pathlib.Path(os.environ.get("DATA_ROOT", ""))
DIR = DATA_ROOT / "eval" / "armswap" / "open_loop"
OUT = DATA_ROOT / "eval" / "armswap" / "open_loop.json"
REPLAN_EVERY = 8
MIN_MOVE_M = 0.005
GREY = 128
VARIANTS = ("raw", "swapped", "grey")
MODELS = {"pi05_droid": "velocity", "pi05_droid_jointpos_polaris": "position"}
BOOT = 2000


# ------------------------------------------------------------------------------------------------ prepare
def prepare(task: str) -> None:
    from bridge.policies import pi05_droid
    from bridge.policies.common import DroidObs

    from datagen.armswap import swap_views as G3

    al = __import__("datagen.armswap.cell", fromlist=["alignment"]).alignment()
    f, eps = G3.load_episodes(task)
    env = G3.make_env(task, "enlight")
    rows = {k: [] for k in ("seed", "t", "q", "ghost_ok", "gripper", "tips", "tip_prev", "has_prev", "grip_expert",
                            "raw_ext", "raw_wrist", "sw_ext", "sw_wrist", "prompt")}
    t0 = time.time()
    for e in eps:
        env.reset(**e["reset_kwargs"])
        u = env.unwrapped
        prompt = u.instruction_text(0)
        grp = f[f"traj_{e['episode_id']}"]
        st = grp["env_states"]
        n = len(st["articulations"][u.agent.robot.name])  # states 0 .. n-1
        act = np.asarray(grp["actions"])
        drv = G3.GhostDriver(u)

        def tip(t):
            u.set_state_dict(G3.states_at(st, t))
            return u.agent.tcp_pose7_base()[0].double().numpy()[:3]

        for t in range(0, n - REPLAN_EVERY, REPLAN_EVERY):
            tips = np.stack([tip(t + k) for k in range(REPLAN_EVERY + 1)])
            prev = tip(t - 1) if t > 0 else tips[0]
            u.set_state_dict(G3.states_at(st, t))
            g = drv.place()
            gap = float(u.agent.gripper_width[0])
            grip = float(np.clip(al.width_to_gripper(gap), 0.0, 1.0))
            im = {m: u.capture(m, cams=("exterior", "wrist")) for m in ("raw", "swapped")}
            req = {m: pi05_droid.build_request(DroidObs(im[m]["exterior"]["rgb"], im[m]["wrist"]["rgb"], g["q"],
                                                         np.zeros(6), grip, prompt)) for m in im}
            ge = (al.width_to_gripper(act[t:t + REPLAN_EVERY, 7]) > 0.5).astype(np.float64)
            for k, v in (("seed", e["seed"]), ("t", t), ("prompt", prompt), ("q", g["q"]), ("ghost_ok", g["ik_ok"]), ("gripper", grip),
                         ("tips", tips), ("tip_prev", prev), ("has_prev", t > 0), ("grip_expert", ge),
                         ("raw_ext", req["raw"]["observation/exterior_image_1_left"]),
                         ("raw_wrist", req["raw"]["observation/wrist_image_left"]),
                         ("sw_ext", req["swapped"]["observation/exterior_image_1_left"]),
                         ("sw_wrist", req["swapped"]["observation/wrist_image_left"])):
                rows[k].append(v)
        print(task, e["seed"], n, len(rows["t"]), round(time.time() - t0, 1), flush=True)
    env.close()
    f.close()
    DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DIR / f"{task}_points.npz", **{k: np.asarray(v) for k, v in rows.items()})


# ------------------------------------------------------------------------------------------------ query
def grey_images():
    from openpi_client import image_tools

    g = np.full((180, 320, 3), GREY, np.uint8)
    r = image_tools.resize_with_pad(g, 224, 224)
    return r, r.copy()


def query(model: str, port: int, tasks=("bowl", "drawer")) -> None:
    from bridge.policies.common import PolicyClient

    cl = PolicyClient("127.0.0.1", port)
    gext, gwr = grey_images()
    for task in tasks:
        P = np.load(DIR / f"{task}_points.npz")
        assert P["prompt"].shape == P["t"].shape, "points without per-point prompts: run prepare again"
        out = {v: [] for v in VARIANTS}
        for i in range(len(P["t"])):
            base = {"observation/joint_position": np.asarray(P["q"][i], dtype=np.float64),
                    "observation/gripper_position": np.array([float(P["gripper"][i])], dtype=np.float64),
                    "prompt": str(P["prompt"][i])}
            for v, (ext, wr) in (("raw", (P["raw_ext"][i], P["raw_wrist"][i])), ("swapped", (P["sw_ext"][i], P["sw_wrist"][i])),
                                 ("grey", (gext, gwr))):
                req = {"observation/exterior_image_1_left": np.ascontiguousarray(ext),
                       "observation/wrist_image_left": np.ascontiguousarray(wr)} | base
                out[v].append(np.asarray(cl.infer(req)["actions"], dtype=np.float64))
        np.savez_compressed(DIR / f"{model}_{task}_responses.npz", **{v: np.stack(out[v]) for v in VARIANTS},
                            latency_s=np.asarray(cl.latencies_s))
        print(model, task, len(P["t"]), "points", "median latency %.3f s" % np.median(cl.latencies_s), flush=True)


# ------------------------------------------------------------------------------------------------ evaluate
def tip_path(form: str, raw: np.ndarray, q0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from bridge.adapters.virtual_franka import VirtualFranka
    from bridge.policies import pi05_droid, pi05_droid_jointpos_polaris

    from datagen.armswap import cell

    vf = VirtualFranka(cell.alignment(), q0, state_update="franka_response")
    if form == "velocity":
        ch = pi05_droid.native_chunk({"actions": raw}, REPLAN_EVERY)
        arm, grip = ch["joint_velocity"], ch["gripper"]
    else:
        ch = pi05_droid_jointpos_polaris.native_chunk({"actions": raw}, REPLAN_EVERY)
        arm, grip = ch["joint_position"], ch["gripper"]
    p = []
    for k in range(REPLAN_EVERY):
        pose7, _ = (vf.apply if form == "velocity" else vf.apply_target)(arm[k], float(grip[k]))
        p.append(pose7[:3])
    return np.asarray(p), np.asarray(grip, dtype=np.float64)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 1e-9 and nb > 1e-9 else float("nan")


def boot_mean(x: np.ndarray, groups: np.ndarray, rng, stat=np.nanmean) -> list[float]:
    """95% interval of stat over episodes (resampling whole episodes)."""
    ug = np.unique(groups)
    idx = {g: np.nonzero(groups == g)[0] for g in ug}
    vals = []
    for _ in range(BOOT):
        pick = rng.choice(ug, len(ug), replace=True)
        vals.append(stat(np.concatenate([x[idx[g]] for g in pick])))
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def evaluate() -> dict:
    rng = np.random.default_rng(0)
    res = {"min_move_m": MIN_MOVE_M, "replan_every": REPLAN_EVERY, "tasks": {}}
    for task in ("bowl", "drawer"):
        P = np.load(DIR / f"{task}_points.npz")
        tips, seeds = P["tips"], P["seed"]
        d_exp = tips[:, -1] - tips[:, 0]
        moving = np.linalg.norm(d_exp, axis=1) >= MIN_MOVE_M
        refs = {}
        z = np.linalg.norm(tips[:, -1] - tips[:, 0], axis=1)
        vel = tips[:, 0] - P["tip_prev"]
        cv_end = tips[:, 0] + REPLAN_EVERY * vel
        cv_ok = P["has_prev"].astype(bool) & moving
        refs["zero_motion"] = {"dist8_median_mm": 1000 * float(np.median(z)), "dist8_p90_mm": 1000 * float(np.percentile(z, 90)),
                               "gripper_agree": float(np.mean(P["grip_expert"] == (P["gripper"][:, None] > 0.5)))}
        cvd = np.linalg.norm(cv_end - tips[:, -1], axis=1)
        cvc = np.array([cosine(a, b) for a, b in zip(REPLAN_EVERY * vel, d_exp)])
        refs["constant_velocity"] = {"cos_mean": float(np.nanmean(cvc[cv_ok])), "cos_ci": boot_mean(cvc[cv_ok], seeds[cv_ok], rng),
                                     "n_cos": int(cv_ok.sum()), "dist8_median_mm": 1000 * float(np.median(cvd[P["has_prev"].astype(bool)])),
                                     "dist8_p90_mm": 1000 * float(np.percentile(cvd[P["has_prev"].astype(bool)], 90))}
        tres = {"points": int(len(seeds)), "episodes": int(len(np.unique(seeds))), "moving_windows": int(moving.sum()),
                "ghost_ik_fail": int((~P["ghost_ok"].astype(bool)).sum()), "prompts": {str(k): int(n) for k, n in zip(*np.unique(P["prompt"], return_counts=True))}, "references": refs,
                "models": {}}
        for model, form in MODELS.items():
            fp = DIR / f"{model}_{task}_responses.npz"
            if not fp.exists():
                continue
            R = np.load(fp)
            per = {}
            for v in VARIANTS:
                cos, d8, ga = [], [], []
                for i in range(len(seeds)):
                    p, g = tip_path(form, R[v][i], P["q"][i])
                    cos.append(cosine(p[-1] - tips[i, 0], d_exp[i]))
                    d8.append(float(np.linalg.norm(p[-1] - tips[i, -1])))
                    ga.append(float(np.mean((g > 0.5) == (P["grip_expert"][i] > 0.5))))
                cos, d8, ga = np.array(cos), np.array(d8), np.array(ga)
                per[v] = {"cos": cos, "d8": d8, "ga": ga}
            mres = {}
            for v in VARIANTS:
                c, d, g = per[v]["cos"], per[v]["d8"], per[v]["ga"]
                mres[v] = {"cos_mean": float(np.nanmean(c[moving])), "cos_ci": boot_mean(c[moving], seeds[moving], rng),
                           "dist8_median_mm": 1000 * float(np.median(d)), "dist8_p90_mm": 1000 * float(np.percentile(d, 90)),
                           "dist8_mean_mm": 1000 * float(np.mean(d)), "gripper_agree": float(np.mean(g)),
                           "gripper_agree_ci": boot_mean(g, seeds, rng, np.mean)}
            for a, b in (("raw", "swapped"), ("swapped", "grey"), ("raw", "grey")):
                dc = per[a]["cos"] - per[b]["cos"]
                dd = 1000 * (per[a]["d8"] - per[b]["d8"])
                dg = per[a]["ga"] - per[b]["ga"]
                mres[f"{a}-{b}"] = {"cos_diff_mean": float(np.nanmean(dc[moving])), "cos_diff_ci": boot_mean(dc[moving], seeds[moving], rng),
                                    "dist8_diff_mean_mm": float(np.mean(dd)), "dist8_diff_ci_mm": boot_mean(dd, seeds, rng, np.mean),
                                    "gripper_diff_mean": float(np.mean(dg)), "gripper_diff_ci": boot_mean(dg, seeds, rng, np.mean)}
            mres["latency_median_s"] = float(np.median(R["latency_s"]))
            tres["models"][model] = mres
        res["tasks"][task] = tres
    OUT.write_text(json.dumps(res, indent=1))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["prepare", "query", "evaluate"])
    ap.add_argument("--task", default="all")
    ap.add_argument("--model", default=None)
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    if args.part == "prepare":
        for task in (("bowl", "drawer") if args.task == "all" else (args.task,)):
            prepare(task)
    elif args.part == "query":
        assert args.model in MODELS, args.model
        query(args.model, args.port, ("bowl", "drawer") if args.task == "all" else (args.task,))
    else:
        r = evaluate()
        print(json.dumps({t: {m: {v: (round(x["cos_mean"], 3), round(x["dist8_median_mm"], 1), round(x["gripper_agree"], 3))
                                  for v, x in mm.items() if v in VARIANTS} for m, mm in tr["models"].items()}
                          for t, tr in r["tasks"].items()}))


if __name__ == "__main__":
    main()
