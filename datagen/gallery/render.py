#!/usr/bin/env python3
"""Gallery clips: one clip per selected episode, rendered from the saved simulator states, and the flag check.

For every episode of gallery_index.json (datagen/gallery/select.py), in a CPU environment of the run's task, control mode and options (render only, no policy, no physics step):
reset(seed, reconfigure=True) builds the episode's scene (object identity, drawer size: drawn per environment from its
seed), checked against the log; then, for t = 0..L, set_state_dict(state after t steps), render, and compose one frame:
  left   a third-person view (an added render-only camera, 512 x 384) of the robot, the table and the objects;
  right  the two policy cameras as the task renders them, exterior above wrist (320 x 180 each); for I1 and I2 the
         160 x 90 images the policy received (datagen/dp/rgb.py EnlightRGBObs, the same code), enlarged 2x without
         smoothing;
  below  a timeline: one row per condition of the success predicate and per stage flag (filled where true), the
         gripper command (closed / open), a mark at the first success step and a cursor at the current step;
  top    run, class, seed, step t / L and live values (bowl: object height above the table, object - bowl centre
         distance, how far the bowl has moved, bowl speed, commanded pad gap; drawer: opening, tool speed).
One frame per control step, 15 frames per second, H.264 yuv420p (libx264 of imageio-ffmpeg).

Flag check. At every step t >= 1 the task's own evaluate() runs on the restored state, with its contact queries answered by
the contact force vectors logged at that step (contacts are not part of the simulator state; datagen/gallery/steplog.py
BOWL_VECTORS); every flag must equal the logged one, and success recomputed as 5 consecutive steps of the recomputed
success_now must equal the logged success. For I1 and I2, the md5 of the re-rendered policy image must equal the md5
logged when the policy saw it, at every frame.
Writes $DG/gallery/clips/<run>_<seed>.mp4, $DG/gallery/frames/<run>_<seed>.npz (the third-person frames the still
sheets need: the 8 frames of the sheet rule) and $DG/gallery/render/<run>_<seed>.json (flag check result, render time).
Usage: source env.sh && taskset -c $DATAGEN_CPUS $DG_PY datagen/gallery/render.py --index <gallery_index.json> \
           [--runs P2 S3] [--workers 3]
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import multiprocessing as mp
import os
import pathlib
import subprocess
import time

import numpy as np

W3, H3 = 512, 384  # third-person view
WC, HC = 320, 180  # policy cameras
GAP = 8
HEAD = 56
ROW = 11
LABEL_W = 196
FPS = 15
CAM_EYE = [0.62, -0.78, 0.78]  # world frame; the table top is at z = 0, the robot base at (-0.465, 0, 0.15)
CAM_TARGET = [-0.16, 0.0, 0.16]
CAM_FOV_DEG = 50.0

BOWL_ROWS = [("success", "success (5 steps held)"), ("success_now", "all conditions now"),
             ("obj_rests_in_bowl", "object at rest in bowl"), ("gripper_open", "gripper open"),
             ("gripper_clear", "gripper clear of object"), ("is_robot_static", "robot still"),
             ("obj_in_bowl", "object in bowl"), ("grasp_valid", "object held (grasp test)"),
             ("is_grasped", "fingers press on object"), ("_closed", "gripper command: closed")]
DRAWER_ROWS = [("success", "success (5 steps held)"), ("success_now", "all conditions now"),
               ("drawer_closed", "drawer within 1 cm of closed"), ("is_robot_static", "robot still"),
               ("_touch", "robot touches drawer"), ("_closed", "gripper command: closed")]
ROW_COLOURS = {"success": (64, 190, 110), "success_now": (110, 200, 150), "_closed": (190, 140, 230),
               "_touch": (230, 160, 70), "is_grasped": (200, 200, 120), "grasp_valid": (230, 160, 70),
               "obj_in_bowl": (230, 160, 70)}
COND_COLOUR = (90, 160, 235)


@functools.lru_cache(maxsize=None)
def font(size: int, bold: bool = False):
    import matplotlib
    from PIL import ImageFont

    d = pathlib.Path(matplotlib.__file__).parent / "mpl-data/fonts/ttf"
    return ImageFont.truetype(str(d / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def fitted(d, text: str, width: float, size: int, bold: bool = False):
    """The font of `size`, made smaller until `text` fits into `width` pixels (nothing burned in is cut off)."""
    while size > 7 and d.textlength(text, font=font(size, bold)) > width:
        size -= 1
    return font(size, bold)


def frame_size(task: str) -> tuple[int, int]:
    rows = BOWL_ROWS if task == "bowl" else DRAWER_ROWS
    h = HEAD + H3 + GAP + len(rows) * ROW + 22
    return W3 + GAP + WC, h + (h % 2)


def gripper_closed(e: dict, task: str) -> np.ndarray:
    """The timeline's gripper-command row: bowl, commanded pad gap below the object's smallest width (the command
    squeezes it); drawer, below 50 mm."""
    thr = float(e["meta_obj_min_width"]) if task == "bowl" else 0.05
    return e["gap_cmd"] < thr


def render_env(run: str, meta: dict):
    import gymnasium as gym

    import mani_skill.envs  # noqa: F401
    from mani_skill.utils import sapien_utils

    import datagen.tasks  # noqa: F401
    from datagen.dp.common import LABELS
    from datagen.gallery.runs import RUNS

    R = RUNS[run]
    if R["kind"] == "ppo":
        env_id, kw = R["env_id"], {k: v for k, v in meta["env_kwargs"].items()}
    elif R["kind"] == "dp":
        env_id, kw = meta["env_id"], dict(meta["env_kwargs"])
        kw["control_mode"] = LABELS[meta["labels"]]["control_mode"]
    elif R["kind"] == "analytical":
        env_id, kw = R["env_id"], dict(control_mode="pd_joint_pos", reward_mode="dense")
        if R["task"] == "bowl":
            kw["level"] = R["level"]
    else:
        env_id, kw = R["env_id"], dict(control_mode="pd_ee_delta_pose_envelope", reward_mode="dense")
    kw.update(obs_mode="rgb", sim_backend="physx_cpu", render_mode="rgb_array",
              human_render_camera_configs=dict(pose=sapien_utils.look_at(eye=CAM_EYE, target=CAM_TARGET), width=W3,
                                               height=H3, fov=float(np.deg2rad(CAM_FOV_DEG))))
    env = gym.make(env_id, **kw)
    rgbw = None
    if R.get("rgb"):
        from datagen.dp.rgb import EnlightRGBObs

        rgbw = EnlightRGBObs(env, factor=2)
    return env, rgbw


class ContactPatch:
    """Answers the task's contact queries from the logged force vectors of the current step."""

    def __init__(self, u, e: dict, dtype: str):
        import torch

        from datagen.gallery.steplog import BOWL_VECTORS, named_bodies

        self.nb = {id(v): k for k, v in named_bodies(u).items()}
        self.e, self.t = e, 0
        self.pairs = set(BOWL_VECTORS)
        self.dtype = getattr(torch, dtype)
        self.queries: set = set()

    def __call__(self, a, b):
        import torch

        key = (self.nb.get(id(a)), self.nb.get(id(b)))
        if key not in self.pairs:
            raise KeyError(f"contact query not logged: {key}")
        self.queries.add(key)
        return torch.as_tensor(self.e[f"f_{key[0]}_{key[1]}"][self.t - 1], dtype=self.dtype)[None, :]


def compose(task, run, cls, seed, t, L, third, ext, wrist, e, live, first_succ, rgb_policy, fonts):
    from PIL import Image, ImageDraw

    Wf, Hf = frame_size(task)
    img = Image.new("RGB", (Wf, Hf), (17, 17, 19))
    img.paste(Image.fromarray(third), (0, HEAD))
    x1 = W3 + GAP
    if rgb_policy:
        ext = np.repeat(np.repeat(ext, 2, axis=0), 2, axis=1)
        wrist = np.repeat(np.repeat(wrist, 2, axis=0), 2, axis=1)
    img.paste(Image.fromarray(ext), (x1, HEAD))
    img.paste(Image.fromarray(wrist), (x1, HEAD + HC + 4))
    d = ImageDraw.Draw(img)
    f1, f2, f3 = fonts
    title = f"{run}  ·  {cls}  ·  seed {seed}  ·  step {t} / {L}"
    d.text((8, 6), title, fill=(245, 245, 245), font=fitted(d, title, Wf - 16, f1.size, True))
    d.text((8, 30), live, fill=(200, 200, 205), font=fitted(d, live, Wf - 16, f2.size))
    # I1, I2 take these images as input (at 160 x 90); every other run's policy or generator uses state, not images
    tag = "160 x 90 policy input, enlarged 2x, no smoothing" if rgb_policy else "task camera, 320 x 180"
    for y, nm in ((HEAD, "exterior"), (HEAD + HC + 4, "wrist")):
        lab = f"{nm}: {tag}"
        d.rectangle([x1, y, x1 + WC - 1, y + 15], fill=(0, 0, 0))
        d.text((x1 + 4, y + 1), lab, fill=(235, 235, 235), font=fitted(d, lab, WC - 8, f3.size))
    lab = "third-person view (render only)"
    d.rectangle([0, HEAD, int(d.textlength(lab, font=f3)) + 8, HEAD + 15], fill=(0, 0, 0))
    d.text((4, HEAD + 1), lab, fill=(235, 235, 235), font=f3)
    rows = BOWL_ROWS if task == "bowl" else DRAWER_ROWS
    y0 = HEAD + H3 + GAP
    bx0, bx1 = LABEL_W, Wf - 8
    cw = (bx1 - bx0) / max(L, 1)
    for k, (key, label) in enumerate(rows):
        y = y0 + k * ROW
        d.text((8, y - 1), label, fill=(210, 210, 215), font=f3)
        d.rectangle([bx0, y + 1, bx1, y + ROW - 2], fill=(40, 40, 46))
        v = e["_rows"][key]
        col = ROW_COLOURS.get(key, COND_COLOUR)
        on = np.flatnonzero(v)
        if len(on):  # draw runs of True
            starts = on[np.r_[True, np.diff(on) > 1]]
            ends = on[np.r_[np.diff(on) > 1, True]]
            for s0, s1 in zip(starts, ends):  # step index s (0-based) covers [s, s + 1) * cw
                d.rectangle([bx0 + s0 * cw, y + 1, bx0 + (s1 + 1) * cw - 1, y + ROW - 2], fill=col)
    yb = y0 + len(rows) * ROW
    if first_succ:
        xs = bx0 + (first_succ - 0.5) * cw
        d.line([xs, y0, xs, yb + 2], fill=(255, 220, 60), width=2)
        d.text((xs + 3, yb + 4), f"first success, step {first_succ}", fill=(255, 220, 60), font=f3)
    if t >= 1:
        xc = bx0 + (t - 0.5) * cw
        d.line([xc, y0 - 2, xc, yb + 2], fill=(255, 255, 255), width=1)
    d.text((8, yb + 4), f"steps 1 to {L}", fill=(150, 150, 155), font=f3)
    return np.asarray(img)


class Encoder:
    def __init__(self, path: pathlib.Path, w: int, h: int, crf: int = 23):
        import imageio_ffmpeg

        self.path = path
        tmp = path.with_suffix(".tmp.mp4")
        self.tmp = tmp
        self.p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo",
                                   "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                                   "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", "-threads", "2",
                                   "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray):
        self.p.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())

    def close(self):
        self.p.stdin.close()
        rc = self.p.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed ({rc}) for {self.path}")
        os.replace(self.tmp, self.path)


def dist(m: float) -> str:
    return f"{100 * m:.1f} cm" if abs(m) < 1.0 else f"{m:.2f} m"


def live_values(u, task: str, e: dict, t: int) -> str:
    """The header's live values at frame t (after t steps), from the restored state; speeds from the log (step t)."""
    from mani_skill.utils import common

    if task == "bowl":
        op = common.to_numpy(u.obj.pose.p)[0].astype(float)
        bp = common.to_numpy(u.bowl.pose.p)[0].astype(float)
        vb = float(e["bowl_speed"][t - 1]) if t >= 1 else 0.0
        gc = 1000 * float(common.to_numpy(u.agent.controller.controllers["gripper"].get_state()["gap_command"]).reshape(-1)[0])
        return (f"object centre {dist(op[2])} above table · object to bowl centre {dist(np.linalg.norm(op[:2] - bp[:2]))}"
                f" · bowl moved {dist(np.linalg.norm(bp[:2] - e['bowl_p0'][:2]))} · bowl speed {vb:.2f} m/s · "
                f"commanded pad gap {gc:.0f} mm")
    o = float(common.to_numpy(u.opening).reshape(-1)[0])
    vt = float(e["tcp_speed"][t - 1]) if t >= 1 else 0.0
    return f"drawer opening {100 * o:.1f} cm · tool speed {vt:.2f} m/s"


def sheet_steps(L: int, event: int) -> tuple[list[int], list[int]]:
    """The still sheet's frames: 4 spread evenly over 0..L, and 4 consecutive around the event step (clipped)."""
    even = [int(round(x)) for x in np.linspace(0, L, 4)]
    a = min(max(event - 2, 0), max(L - 3, 0))
    return even, [s for s in range(a, a + 4) if s <= L]


def load_run(run: str, cache: dict):
    """The run's logged arrays, saved states and a render environment (one run at a time per process)."""
    from datagen.gallery.runs import data_dir

    if run not in cache:
        cache.clear()
        meta = json.loads((data_dir() / f"{run}.json").read_text())
        z = np.load(data_dir() / f"{run}.npz")
        arr = {k: z[k] for k in z.files}
        states = np.load(data_dir() / f"{run}_states.npy", mmap_mode="r")
        env, rgbw = render_env(run, meta)
        cache[run] = (meta, arr, states, env, rgbw)
    return cache[run]


def replay(job: dict, cache: dict, images: bool = True) -> dict:
    """Restore the episode's saved states one by one; recompute the flags (flag check); if images, render and encode the clip
    and keep the still-sheet frames."""
    from mani_skill.utils import common

    from datagen.gallery.classify import ep_view, first, touched_drawer
    from datagen.gallery.runs import RUNS, dg
    from datagen.gallery.steplog import BOWL_FLAGS, DRAWER_FLAGS, flatten_state, unflatten_state
    from datagen.gallery.wrapper import obs_hash

    run, seed, cls = job["run"], int(job["seed"]), job.get("class", "")
    task = RUNS[run]["task"]
    t_start = time.time()
    meta, arr, states, env, rgbw = load_run(run, cache)
    u = env.unwrapped
    j = int(np.flatnonzero(arr["seed"] == seed)[0])
    e = ep_view(arr, j)
    L = e["L"]
    env.reset(seed=seed, options=dict(reconfigure=True))
    if task == "bowl":
        scene_ok = str(u.model_ids[0]) == str(e["meta_object_id"])
    else:
        scene_ok = bool(np.array_equal(np.asarray(u.unit_sizes[0], np.float32), np.asarray(e["meta_unit_sizes"], np.float32)))
    _, layout_now = flatten_state(u.get_state_dict())
    assert [list(x) for x in layout_now] == [list(x) for x in meta["layout"]], (layout_now, meta["layout"])
    flags = BOWL_FLAGS if task == "bowl" else DRAWER_FLAGS
    if task == "bowl":  # the task's contact queries, answered from the log (contacts are not part of the state)
        patch = ContactPatch(u, e, str(e.get("meta_vec_dtype", "float32")))
        u.scene.get_pairwise_contact_forces = patch
    else:
        patch = None
    rows = {}
    for key, _ in (BOWL_ROWS if task == "bowl" else DRAWER_ROWS):
        rows[key] = (gripper_closed(e, task) if key == "_closed" else touched_drawer(e) if key == "_touch"
                     else e[key].astype(bool))
    e["_rows"] = rows
    first_succ = first(e["success"].astype(bool))
    enc = None
    if images:
        fonts = (font(15, True), font(12), font(10))
        Wf, Hf = frame_size(task)
        clips, frames_dir = dg() / "gallery" / "clips", dg() / "gallery" / "frames"
        for p in (clips, frames_dir):
            p.mkdir(parents=True, exist_ok=True)
        enc = Encoder(clips / f"{run}_{seed}.mp4", Wf, Hf)
        even, around = sheet_steps(L, int(job["event_step"]))
        keep = sorted(set(even + around))
        kept_frames = {}
    mism: list = []
    md5_bad: list = []
    streak = 0
    rec = {k: np.zeros(L, bool) for k in flags}  # the recomputed flags, to classify the episode from them too
    d_gap, d_tcp = 0.0, 0.0  # largest |recomputed - logged| pad gap and tool position (m): link poses after a restore
    for t in range(L + 1):
        u.set_state_dict(unflatten_state(np.asarray(states[j, t]), meta["layout"]))
        info = None
        if t >= 1:
            if patch is not None:
                patch.t = t
            info = u.evaluate()
            now = bool(common.to_numpy(info["success_now"]).reshape(-1)[0])
            streak = streak + 1 if now else 0
            gap_r = float(common.to_numpy(u.agent.gripper_width).reshape(-1)[0])
            tcp_r = common.to_numpy(u.agent.tcp_pose7_base()).reshape(-1)[:3].astype(np.float64)
            d_gap = max(d_gap, abs(gap_r - float(e["gap"][t - 1])))
            d_tcp = max(d_tcp, float(np.abs(tcp_r - e["tcp"][t - 1][:3]).max()))
            for k in flags:
                v = bool(common.to_numpy(info[k]).reshape(-1)[0])
                rec[k][t - 1] = v
                if k == "success":
                    rec[k][t - 1] = streak >= 5
                if v != bool(e[k][t - 1]):
                    mism.append({"t": t, "flag": k, "recomputed": v, "logged": bool(e[k][t - 1]),
                                 "gap_logged": float(e["gap"][t - 1]), "gap_recomputed": gap_r,
                                 "tcp_z_logged": float(e["tcp"][t - 1][2]), "tcp_z_recomputed": float(tcp_r[2])})
            if (streak >= 5) != bool(e["success"][t - 1]):
                mism.append({"t": t, "flag": "success (5 consecutive recomputed success_now)", "recomputed": streak >= 5,
                             "logged": bool(e["success"][t - 1])})
        if not images and rgbw is None:
            continue
        obs = u.get_obs(info) if info is not None else u.get_obs()
        if rgbw is not None:
            pol = rgbw.observation(obs)["rgb"]
            if obs_hash({"rgb": pol}) != str(e["obs_md5"][t]):
                md5_bad.append(t)
            pa = common.to_numpy(pol)[0]
            ext, wrist = pa[..., :3], pa[..., 3:6]
        else:
            ext = common.to_numpy(obs["sensor_data"]["exterior"]["rgb"])[0]
            wrist = common.to_numpy(obs["sensor_data"]["wrist"]["rgb"])[0]
        if not images:
            continue
        third = common.to_numpy(env.render())[0].astype(np.uint8)
        fr = compose(task, run, cls, seed, t, L, third, ext, wrist, e, live_values(u, task, e, t), first_succ,
                     rgbw is not None, fonts)
        enc.write(fr)
        if t in keep:
            kept_frames[t] = third
    from datagen.gallery.classify import classify

    e_rec = dict(e)
    e_rec.update(rec)
    cls_logged, cls_rec = classify(e, task, run), classify(e_rec, task, run)
    res = {"run": run, "seed": seed, "class": cls, "L": L, "scene_ok": scene_ok, "flags_compared": list(flags),
           "class_from_logged_flags": cls_logged, "class_from_recomputed_flags": cls_rec,
           "steps_compared": L, "n_mismatches": len(mism), "mismatches": mism[:50], "md5_checked": rgbw is not None,
           "md5_mismatch_steps": md5_bad,
           "contact_queries": sorted("|".join(q) for q in patch.queries) if patch else [],
           "max_abs_gap_diff_m": d_gap, "max_abs_tcp_diff_m": d_tcp,
           "images": images, "started": t_start, "finished": time.time()}
    if images:
        enc.close()
        np.savez_compressed(frames_dir / f"{run}_{seed}.npz", steps=np.array(sorted(kept_frames)),
                            frames=np.stack([kept_frames[s] for s in sorted(kept_frames)]))
        res["frame_size"] = list(frame_size(task))
        rdir = dg() / "gallery" / "render"
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / f"{run}_{seed}.json").write_text(json.dumps(res, indent=1))
    return res


def worker(args: tuple) -> list[dict]:
    import torch

    jobs, images = args
    torch.set_num_threads(1)
    cache: dict = {}
    out = []
    for jb in jobs:
        r = replay(jb, cache, images)
        print(json.dumps({k: r[k] for k in ("run", "seed", "class", "L", "scene_ok", "n_mismatches",
                                            "md5_mismatch_steps")}), flush=True)
        out.append(r)
    return out


def jobs_from_index(index: dict, runs: list[str] | None) -> list[dict]:
    seen, jobs = set(), []
    for r in index["runs"]:
        if r.get("missing") or (runs and r["run"] not in runs):  # missing: not collected (select.py)
            continue
        ev = {e["seed"]: e for e in r["episodes"]}
        for grp in r["groups"]:
            for s in grp["seeds"]:
                if (r["run"], s) in seen:
                    continue
                seen.add((r["run"], s))
                jobs.append({"run": r["run"], "seed": s, "class": ev[s]["class"], "event_step": ev[s]["event_step"]})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", help="gallery_index.json: render its episodes")
    ap.add_argument("--runs", nargs="*")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--check-only", nargs="*", metavar="RUN:SEED",
                    help="flag recomputation only, no image (works without an index)")
    ap.add_argument("--probe", nargs=3, metavar=("RUN", "SEED", "STEP"), help="one third-person PNG (camera placement)")
    ap.add_argument("--out", help="PNG path for --probe")
    args = ap.parse_args()
    if args.probe:
        from PIL import Image
        from mani_skill.utils import common

        from datagen.gallery.runs import data_dir
        from datagen.gallery.steplog import unflatten_state

        run, seed, step = args.probe[0], int(args.probe[1]), int(args.probe[2])
        meta = json.loads((data_dir() / f"{run}.json").read_text())
        env, _ = render_env(run, meta)
        z = np.load(data_dir() / f"{run}.npz")
        j = int(np.flatnonzero(z["seed"] == seed)[0])
        states = np.load(data_dir() / f"{run}_states.npy", mmap_mode="r")
        env.reset(seed=seed, options=dict(reconfigure=True))
        env.unwrapped.set_state_dict(unflatten_state(np.asarray(states[j, step]), meta["layout"]))
        Image.fromarray(common.to_numpy(env.render())[0].astype(np.uint8)).save(args.out)
        print(args.out)
        return
    if args.check_only is not None:
        jobs = [{"run": x.split(":")[0], "seed": int(x.split(":")[1])} for x in args.check_only]
        images = False
    else:
        index_path = pathlib.Path(args.index)
        index_md5 = hashlib.md5(index_path.read_bytes()).hexdigest()
        index = json.loads(index_path.read_text())
        jobs = jobs_from_index(index, args.runs)
        images = True
        print(json.dumps({"index": str(index_path), "index_md5": index_md5, "jobs": len(jobs)}), flush=True)
    by_run: dict[str, list] = {}
    for jb in jobs:
        by_run.setdefault(jb["run"], []).append(jb)
    chunks: list[list] = [[] for _ in range(max(args.workers, 1))]
    for run, jl in sorted(by_run.items(), key=lambda kv: -len(kv[1])):
        min(chunks, key=len).extend(jl)
    t0 = time.time()
    if args.workers > 1:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            res = [r for rr in pool.map(worker, [(c, images) for c in chunks if c]) for r in rr]
    else:
        res = worker((jobs, images))
    bad = [r for r in res if r["n_mismatches"] or not r["scene_ok"]]
    md5 = [r for r in res if r["md5_checked"]]
    print(json.dumps({"episodes": len(res), "images": images, "wall_s": round(time.time() - t0, 1),
                      "flag_check_failures": len(bad), "md5_episodes": len(md5),
                      "md5_frames_differing": sum(len(r["md5_mismatch_steps"]) for r in md5),
                      "md5_frames": sum(r["L"] + 1 for r in md5)}), flush=True)


if __name__ == "__main__":
    main()
