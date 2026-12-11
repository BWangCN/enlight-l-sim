"""Clips and still sheets of the arm-swap task.

    python -m datagen.armswap.clips episodes --models pi05_droid,... --seeds 30000000:30000010 [--workers 3]
    python -m datagen.armswap.clips open_loop
    python -m datagen.armswap.clips sheets

Episode clips: one per model, task and seed, with time-aligned columns A, B, C (the oracle: A and B), B and C in the
sync given by --sync (runner.py; default replan). In each column:
  above   the two 224 x 224 images exactly as the model received them (the request arrays the runner stored; for the
          oracle, the images built for a model), held for the REPLAN_EVERY steps their chunk drives;
  below   a third-person view of what really happened (the Franka in A, the Enlight in B and C): the task's render
          camera (448 x 336), rendered from the simulator state the runner logged after every step (render only; the
          ghost hidden);
  burned  the instruction, the step, the stage ladder as a timeline (one row per rung, filled at the steps its condition
          holds, with the cursor at the current step), the gripper command (a timeline row) and live values
          (tool-to-target distance; E2 in B and C).
Whole episodes (EPISODE_STEPS frames), 15 frames per second, H.264 (the gallery's encoder). The six evenly spaced
third-person frames of every column are kept for the still sheets.
Open-loop clip per task: the first expert episode (seed order): at each query point, raw and swapped exterior and wrist
images side by side as the models received them, with the expert's tip path over the next 8 steps and each model's
predicted tip path (from that image set) drawn into the exterior images; each query point is held for its 8 steps.
Sheets: per model/task pair and its first 3 seeds, one PNG with rows A, B, C (oracle: A, B) of 6 evenly spaced
third-person frames labelled with the step; written to --sheet-dir.
Output: $DG/gallery/armswap_clips/ (clips, stills).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import pathlib
import time

import numpy as np

DG = pathlib.Path(os.environ.get("DG", ""))
DATA_ROOT = pathlib.Path(os.environ.get("DATA_ROOT", ""))
RUNS = DATA_ROOT / "eval" / "armswap" / "runs"
CLIPS = DG / "gallery" / "armswap_clips"
CW = 448  # column width
TP_H = 336  # third-person height
IM = 224
GAP = 8
HEAD = 44
TITLE_H = 22
LIVE_H = 18
ROW_H = 9
FPS = 15
STILLS = 6
ZOOM = 2  # open-loop clip
COND_TITLE = {"A": "A  Franka; the model sees the Franka",
              "B": "B  Enlight via the bridge; the model sees the swap",
              "C": "C  Enlight via the bridge; the model sees the Enlight"}
LADDER_ROWS = {"bowl": [("reached", (90, 160, 235)), ("grasped", (240, 170, 60)), ("lifted", (230, 120, 60)),
                        ("in bowl", (150, 110, 230)), ("released, at rest", (110, 200, 150)), ("success", (64, 190, 110))],
               "drawer": [("touched", (90, 160, 235)), ("moved 2 cm", (240, 170, 60)), ("closed (1 cm)", (150, 110, 230)),
                          ("success", (64, 190, 110))]}
GRIP_COLOUR = (200, 200, 200)


def column_flags(task: str, steps: list[dict], open0: float | None) -> np.ndarray:
    """(rows, T) bool: per step, whether each ladder rung's condition holds (the ladder's first steps are where a row
    first fills)."""
    d = np.array([s["tool_to_target_m"] for s in steps])
    if task == "bowl":
        rest_z = steps[0]["obj_rest_z"]
        f = [d <= 0.03, [s["grasp_valid"] for s in steps],
             [s["is_grasped"] and s["obj_pos"][2] - rest_z >= 0.03 for s in steps], [s["obj_in_bowl"] for s in steps],
             [s["obj_rests_in_bowl"] and s["gripper_open"] and not s["is_grasped"] for s in steps],
             [s["success"] for s in steps]]
    else:
        op = np.array([s["opening"] for s in steps])
        f = [[s["drawer_contact"] for s in steps], open0 - op >= 0.02, op <= 0.01, [s["success"] for s in steps]]
    return np.array(f, dtype=bool)


class Column:
    """One condition of one episode: the logged files and a render-only environment of that condition."""

    def __init__(self, model: str, task: str, cond_dir: str, seed: int):
        import gymnasium as gym

        import datagen.armswap.tasks  # noqa: F401
        from datagen.armswap import swap_views as SV, runner

        self.cond = cond_dir.split("_")[0]
        stem = RUNS / model / task / cond_dir / f"seed{seed}"
        self.res = json.loads(pathlib.Path(f"{stem}.json").read_text())
        self.steps = json.loads(pathlib.Path(f"{stem}_steps.json").read_text())
        arr = np.load(f"{stem}.npz")
        self.states = arr["states"]
        self.ext, self.wrist = arr["img_exterior"], arr["img_wrist"]
        robot = "franka" if self.cond == "A" else "enlight"
        self.env = gym.make(runner.TASKS[task], robot=robot, obs_mode="none", sim_backend="physx_cpu",
                            render_mode="rgb_array", sensor_configs=dict(shader_pack=SV.SHADER))
        self.env.reset(seed=seed, options={"reconfigure": True})
        self.u = self.env.unwrapped
        if getattr(self.u, "ghost", None) is not None:
            self.u.ghost.hide()
        open0 = self.res.get("opening_start_m")
        self.flags = column_flags(task, self.steps, open0)
        self.grip = np.array([s["grip_cmd"] > 0.5 for s in self.steps])
        self.T = len(self.steps)

    def third_person(self, t: int) -> np.ndarray:
        import torch

        self.u.set_state(torch.as_tensor(self.states[t], dtype=torch.float32)[None])
        img = self.env.render()
        img = img[0] if hasattr(img, "shape") and len(img.shape) == 4 else img
        return np.asarray(img.cpu().numpy() if hasattr(img, "cpu") else img, dtype=np.uint8)

    def close(self):
        self.env.close()


def draw_column(d, x0: int, y0: int, col: Column, t: int, tp: np.ndarray, canvas, fonts) -> None:
    from PIL import Image

    from datagen.gallery.render import fitted

    q = min(t // 8, len(col.ext) - 1)
    d.rectangle([x0, y0, x0 + CW - 1, y0 + TITLE_H - 1], fill=(38, 42, 52))
    title = COND_TITLE[col.cond] + (f"  (sync {col.res['spec']['sync']})" if col.cond != "A" else "")
    d.text((x0 + 6, y0 + 4), title, fill=(235, 235, 240), font=fitted(d, title, CW - 12, 13, True))
    y = y0 + TITLE_H
    canvas.paste(Image.fromarray(col.ext[q]), (x0, y))
    canvas.paste(Image.fromarray(col.wrist[q]), (x0 + IM, y))
    d.text((x0 + 4, y + 2), f"model input (query at step {8 * q})", fill=(255, 255, 255), font=fonts[10])
    y += IM
    canvas.paste(Image.fromarray(tp), (x0, y))
    d.text((x0 + 4, y + 2), "what happened", fill=(255, 255, 255), font=fonts[10])
    y += TP_H
    s = col.steps[t]
    live = f"tool to target {100 * s['tool_to_target_m']:.1f} cm"
    if col.cond != "A":
        live += f"   E2 {s['e2_mm']:.1f} mm {s['e2_deg']:.1f} deg"
    live += f"   gripper {'closed' if col.grip[t] else 'open'}"
    d.text((x0 + 4, y + 2), live, fill=(230, 230, 230), font=fitted(d, live, CW - 8, 12))
    y += LIVE_H
    rows = list(zip([n for n, _ in LADDER_ROWS[col.task]], col.flags)) + [("gripper closed", col.grip)]
    colours = [c for _, c in LADDER_ROWS[col.task]] + [GRIP_COLOUR]
    lw = 104
    span = CW - lw - 6
    for i, ((name, fl), c) in enumerate(zip(rows, colours)):
        yy = y + i * ROW_H
        d.text((x0 + 2, yy - 1), name, fill=(200, 200, 205), font=fonts[8])
        d.rectangle([x0 + lw, yy + 1, x0 + lw + span, yy + ROW_H - 2], fill=(52, 56, 66))
        on = np.nonzero(fl)[0]
        for k in on:
            xa = x0 + lw + int(span * k / col.T)
            xb = x0 + lw + int(span * (k + 1) / col.T)
            d.rectangle([xa, yy + 1, max(xa, xb - 1), yy + ROW_H - 2], fill=c)
    xc = x0 + lw + int(span * t / col.T)
    d.line([xc, y, xc, y + len(rows) * ROW_H], fill=(255, 255, 255), width=1)


def frame_size(task: str, ncols: int) -> tuple[int, int]:
    nrows = len(LADDER_ROWS[task]) + 1
    h = HEAD + TITLE_H + IM + TP_H + LIVE_H + nrows * ROW_H + 8
    w = ncols * CW + (ncols - 1) * GAP
    return w + (w % 2), h + (h % 2)


def clip_conds(model: str, sync: str) -> list[str]:
    return ["A", f"B_{sync}"] if model.startswith("oracle") else ["A", f"B_{sync}", f"C_{sync}"]


def render_episode(job: tuple) -> dict:
    model, task, seed, sync = job
    import torch

    torch.set_num_threads(1)
    from PIL import Image, ImageDraw

    from datagen.gallery.render import Encoder, font, fitted

    t0 = time.time()
    conds = clip_conds(model, sync)
    cols = [Column(model, task, c, seed) for c in conds]
    for c in cols:
        c.task = task
    T = min(c.T for c in cols)
    W, H = frame_size(task, len(cols))
    CLIPS.mkdir(parents=True, exist_ok=True)
    name = f"{model}_{task}_{seed}"
    enc = Encoder(CLIPS / f"{name}.mp4", W, H)
    fonts = {8: font(8), 10: font(10), 12: font(12)}
    still_t = np.linspace(0, T - 1, STILLS).round().astype(int)
    stills = {c.cond: [] for c in cols}
    prompt = cols[0].res["prompt"]
    for t in range(T):
        canvas = Image.new("RGB", (W, H), (24, 26, 32))
        d = ImageDraw.Draw(canvas)
        head = f'"{prompt}"   {model}   {task}   seed {seed}'
        d.text((8, 6), head, fill=(240, 240, 245), font=fitted(d, head, W - 200, 15, True))
        st = f"step {t} / {T}   ({t / FPS:.1f} s)"
        d.text((W - 190, 6), st, fill=(240, 240, 245), font=font(13))
        d.text((8, 26), "ghost = a drawing without physics; force limit 20 N on; pad thickness estimated",
               fill=(160, 165, 175), font=font(11))
        for i, c in enumerate(cols):
            tp = c.third_person(t)
            if t in still_t:
                stills[c.cond].append(tp)
            draw_column(d, i * (CW + GAP), HEAD, c, t, tp, canvas, fonts)
        enc.write(np.asarray(canvas))
    enc.close()
    np.savez_compressed(CLIPS / f"{name}_stills.npz", steps=still_t, **{k: np.stack(v) for k, v in stills.items()})
    info = {"name": name, "model": model, "task": task, "seed": seed, "conds": conds, "frames": int(T), "w": W, "h": H,
            "success": {c.cond: bool(c.res["success"]) for c in cols}, "render_s": round(time.time() - t0, 1)}
    (CLIPS / f"{name}.json").write_text(json.dumps(info))
    for c in cols:
        c.close()
    return info


# ------------------------------------------------------------------------------------------------ open-loop clip
def project(points_E: np.ndarray) -> np.ndarray:
    """Enlight-base-frame points -> pixel coordinates in the 224 x 224 exterior request image (letterboxed)."""
    from datagen.armswap import cell

    T_world_E = np.eye(4)
    T_world_E[:3, 3] = cell.enlight_base_world()
    T_wc = cell.exterior_cam_world_cv()
    K = cell.intrinsic()
    w, h = cell.image_wh()
    p = (np.linalg.inv(T_wc) @ (T_world_E @ np.c_[points_E, np.ones(len(points_E))].T))[:3].T
    uv = (K @ p.T).T
    uv = uv[:, :2] / uv[:, 2:3]
    s = IM / w
    pad = (IM - int(round(h * s))) // 2
    return np.c_[uv[:, 0] * s, uv[:, 1] * s + pad]


def open_loop_clip(task: str) -> dict:
    """Columns raw and swapped; in each, the exterior image above the wrist image, both as the models received them
    (the 224 x 224 request arrays) but shown without the letterbox bars and enlarged ZOOM x without smoothing, so that
    paths of a few centimetres are visible. Drawn into the exterior image: the expert's tip path over the next 8 steps
    and each model's predicted tip path from that image set (dots at the 8 steps, a ring at the end)."""
    from PIL import Image, ImageDraw

    from datagen.armswap import cell
    from datagen.armswap import open_loop as S1
    from datagen.gallery.render import Encoder, font, fitted

    P = np.load(S1.DIR / f"{task}_points.npz")
    seed0 = int(P["seed"].min())
    idx = np.nonzero(P["seed"] == seed0)[0]
    models = [m for m in S1.MODELS if (S1.DIR / f"{m}_{task}_responses.npz").exists()]
    R = {m: np.load(S1.DIR / f"{m}_{task}_responses.npz") for m in models}
    colours = {"expert": (255, 255, 255), "pi05_droid": (255, 170, 40), "pi05_droid_jointpos_polaris": (80, 200, 255)}
    w, h = cell.image_wh()
    ch = int(round(h * IM / w))  # content rows of the letterboxed request image
    pad = (IM - ch) // 2
    cw, chz = ZOOM * IM, ZOOM * ch
    W, H = 2 * cw + GAP, HEAD + 2 * (18 + chz) + 6
    W += W % 2
    H += H % 2
    CLIPS.mkdir(parents=True, exist_ok=True)
    enc = Encoder(CLIPS / f"open_loop_{task}_{seed0}.mp4", W, H)
    for i in idx:
        paths = {"expert": P["tips"][i]}
        for v in ("raw", "swapped"):
            for m in models:
                p, _ = S1.tip_path(S1.MODELS[m], R[m][v][i], P["q"][i])
                paths[(m, v)] = np.r_[P["tips"][i][:1], p]
        canvas = Image.new("RGB", (W, H), (24, 26, 32))
        d = ImageDraw.Draw(canvas)
        head = (f'open loop on an expert episode (the Enlight)   "{str(P["prompt"][i])}"   {task}   seed {seed0}   '
                f'query at step {int(P["t"][i])}')
        d.text((8, 6), head, fill=(240, 240, 245), font=fitted(d, head, W - 16, 14, True))
        legend = ("tip paths over the next 8 steps: white = expert (the Enlight's actual tool); "
                  + ", ".join(f"{'orange' if m == 'pi05_droid' else 'blue'} = {m}" for m in models)
                  + f" (from that image set). Images enlarged {ZOOM}x, letterbox bars not shown.")
        d.text((8, 26), legend, fill=(170, 175, 185), font=fitted(d, legend, W - 16, 11))
        for j, (v, ext, wr) in enumerate((("raw", P["raw_ext"][i], P["raw_wrist"][i]), ("swapped", P["sw_ext"][i], P["sw_wrist"][i]))):
            x0 = j * (cw + GAP)
            im = Image.fromarray(np.ascontiguousarray(ext[pad:pad + ch])).resize((cw, chz), Image.NEAREST)
            dd = ImageDraw.Draw(im)
            for key, pts in paths.items():
                if key != "expert" and key[1] != v:
                    continue
                c = colours["expert" if key == "expert" else key[0]]
                uv = project(pts)
                uv = np.c_[ZOOM * uv[:, 0], ZOOM * (uv[:, 1] - pad)]
                dd.line([tuple(x) for x in uv], fill=c, width=2)
                for x in uv[1:]:
                    dd.ellipse([x[0] - 1.5, x[1] - 1.5, x[0] + 1.5, x[1] + 1.5], fill=c)
                dd.ellipse([uv[-1, 0] - 4, uv[-1, 1] - 4, uv[-1, 0] + 4, uv[-1, 1] + 4], outline=c, width=2)
            y = HEAD
            d.text((x0 + 4, y + 2), f"{v}: exterior image (with the tip paths)", fill=(230, 230, 230), font=font(12))
            canvas.paste(im, (x0, y + 18))
            y += 18 + chz
            d.text((x0 + 4, y + 2), f"{v}: wrist image", fill=(230, 230, 230), font=font(12))
            canvas.paste(Image.fromarray(np.ascontiguousarray(wr[pad:pad + ch])).resize((cw, chz), Image.NEAREST), (x0, y + 18))
        frame = np.asarray(canvas)
        for _ in range(8):
            enc.write(frame)
    enc.close()
    info = {"name": f"open_loop_{task}_{seed0}", "task": task, "seed": seed0, "frames": int(8 * len(idx)), "w": W, "h": H,
            "models": models}
    (CLIPS / f"open_loop_{task}_{seed0}.json").write_text(json.dumps(info))
    return info


# ------------------------------------------------------------------------------------------------ sheets
def sheet(model: str, task: str, seed: int, out_dir: pathlib.Path) -> pathlib.Path:
    from PIL import Image, ImageDraw

    from datagen.gallery.render import font

    S = np.load(CLIPS / f"{model}_{task}_{seed}_stills.npz")
    info = json.loads((CLIPS / f"{model}_{task}_{seed}.json").read_text())
    conds = [c for c in ("A", "B", "C") if c in S.files]
    tw, th = 288, 216
    LW = 120  # row label column
    W, H = LW + STILLS * (tw + 4), 30 + len(conds) * (th + 18)
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    rows = "A Franka, B Enlight (model sees the swapped images)" + (", C Enlight (model sees the raw images)" if "C" in conds else "")
    d.text((6, 6), f"{model}   {task}   seed {seed}   rows: {rows}   (third-person views, sync = {info['conds'][-1].split('_')[-1]})",
           fill=(0, 0, 0), font=font(13, True))
    for r, c in enumerate(conds):
        y = 30 + r * (th + 18)
        run = json.loads((RUNS / model / task / next(x for x in info["conds"] if x.split("_")[0] == c) / f"seed{seed}.json").read_text())
        reached = [k for k, v in run["ladder"].items() if v is not None and k != "success"]
        outcome = (f"success\nat step {run['success_step']}" if run["success"] else
                   "no success\nfurthest rung:\n" + (reached[-1].replace("_", " ") if reached else "none"))
        d.text((6, y + th // 2 - 30), c, fill=(0, 0, 0), font=font(18, True))
        d.multiline_text((6, y + th // 2), outcome, fill=(0, 110, 0) if run["success"] else (170, 0, 0), font=font(12), spacing=2)
        for k in range(STILLS):
            x = LW + k * (tw + 4)
            im.paste(Image.fromarray(S[c][k]).resize((tw, th)), (x, y + 14))
            d.text((x + 2, y), f"step {int(S['steps'][k])}", fill=(0, 0, 0), font=font(11))
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"sheet_{model}_{task}_{seed}.png"
    im.save(p)
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["episodes", "open_loop", "sheets"])
    ap.add_argument("--models", default="oracle_velocity,oracle_position,pi05_droid,pi05_droid_jointpos_polaris")
    ap.add_argument("--tasks", default="bowl,drawer")
    ap.add_argument("--seeds", default="30000000:30000010")
    ap.add_argument("--sync", default="replan", choices=["threshold", "replan"], help="the sync of B and C (runner.py)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--sheet-dir", default=None)
    args = ap.parse_args()
    sync = args.sync
    a, b = (int(x) for x in args.seeds.split(":"))
    if args.part == "episodes":
        jobs = []
        for s in range(a, b):
            for m in args.models.split(","):
                for task in args.tasks.split(","):
                    conds = clip_conds(m, sync)
                    if all((RUNS / m / task / c / f"seed{s}.json").exists() for c in conds) and not (CLIPS / f"{m}_{task}_{s}.json").exists():
                        jobs.append((m, task, s, sync))
        print(json.dumps({"jobs": len(jobs)}), flush=True)
        with cf.ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
            for f in cf.as_completed([ex.submit(render_episode, j) for j in jobs]):
                print(json.dumps(f.result()), flush=True)
    elif args.part == "open_loop":
        for task in args.tasks.split(","):
            print(json.dumps(open_loop_clip(task)), flush=True)
    else:
        out = pathlib.Path(args.sheet_dir)
        for m in args.models.split(","):
            for task in args.tasks.split(","):
                for s in range(a, a + 3):
                    if (CLIPS / f"{m}_{task}_{s}_stills.npz").exists():
                        print(sheet(m, task, s, out), flush=True)


if __name__ == "__main__":
    main()
