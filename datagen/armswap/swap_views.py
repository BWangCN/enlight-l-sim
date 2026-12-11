"""Checks of the swap on the 20 expert episodes per task (EXPERT_SEEDS 40000000-40000019, recorded by
datagen/armswap/expert.py, run expert_<task>).

    python -m datagen.armswap.swap_views [--task bowl|drawer|all] [--max_episodes N]

Every recorded state of every episode (in seed order) is restored on the Enlight variant of the task (exact state
replay, CPU backend), and from it three image sets are rendered for both cameras (320 x 180, shader "default", shadows
on; tasks.py capture()):
  raw      the scene as it is (Enlight, Grav and pad visible);
  swapped  Enlight, Grav and pad not rendered, the Franka + Robotiq ghost rendered;
  absent   neither (reference).
The ghost (ghost.py): its base at the virtual Franka's base; its finger opening = the Grav's measured pad gap; its
flange placed so that the Robotiq's pad centre (at that gap) is at the Grav's grasp centre (the alignment profile
table_pad maps the Enlight tool pose into the Franka frame, T_F_E); its arm configuration = the Franka IK solution of
that flange pose closest to the previous frame's ghost (these expert episodes have no virtual Franka; the first frame
is seeded with the Franka's start configuration, cell.start_q_franka()).

Checks:
(a) per frame, the ghost's pad centre (midpoint of the two pad boxes, ghost.pad_centre) against the Grav's grasp centre
    (grav_tcp): position error <= 1 mm and angle between the two frames <= 0.5 deg, in every frame; ghost IK failures
    (pose error above ghost.IK_POS_TOL / IK_ROT_TOL) in < 1% of the frames;
(b) the segmentation of every swapped frame contains no id of an Enlight link (Grav included) or of the pad;
(c) outside both robots' masks and both robots' shadows, raw and swapped agree: >= 99% of those pixels within 2 of 255
    levels (largest channel), in every frame.
    Masks: the Enlight's (with the pad) from the raw segmentation, the ghost's from the swapped segmentation, the union
    dilated by 2 px.
    Shadows: geometric, from shadows.py (a shadow-map test along the scene's shadow-casting light, independent of the
    colour images): the Enlight's (with the pad) with the scene as in raw, the ghost's as in swapped. Neighbourhood
    NEIGH = 7 light-camera texels (16.4 mm), from the renderer's own parameters: SAPIEN's PCF (common/shadow.glsl:
    5 x 5 samples one texel apart, each a textureGather of 2 x 2 texels) lets a caster up to 3 shadow-map texels away
    darken a point, and ManiSkill's shadow map spans 10 m in 2048 texels (4.9 mm), so +-14.6 mm.
    Reported with it, to validate the masks against the renderer and to look for anything of the Enlight left in the
    swapped image (its shadow included): pixels where raw differs from absent outside the Enlight's dilated mask and
    geometric shadow; pixels where swapped differs from absent outside the ghost's dilated mask and geometric shadow
    ("remnants"); and the share of the ghost's visible geometric shadow that the renderer darkens.
    Also computed and reported, not checked: the same comparison with intensity shadows (pixels darker than in absent
    by more than 2 levels in every channel) in place of the geometric ones.
(d) per task, a sheet of 8 raw/swapped pairs, exterior and wrist, evenly spaced over the first episode (seed order).

Also reported, not checked:
- the ghost against the simulated DROID Franka of condition A: every 10th frame, the Franka variant of the task gets
  the same scene state (actors and drawer) and the ghost's joint configuration and gap; its raw images are compared
  with the swapped ones (share of pixels within 2 levels; the wrist camera differs by construction, see wrist_offset);
- whether the wrist camera pose (DROID's camera-to-grasp-centre geometry, fixed to grav_tcp) lies inside the Grav's
  body: the camera centre against the Grav's link meshes (inside a mesh or not, by the generalised winding number;
  distance to the nearest surface, from 20,000 surface samples per mesh), and how much of the wrist image the Grav
  covers, next to how much the Robotiq covers in the swapped image and on the simulated DROID Franka.
Writes $DATA_ROOT/eval/armswap/swap_views.json and the sheets in $DATA_ROOT/eval/armswap/swap_views_sheets/.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

import numpy as np

DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])
OUT = DATA_ROOT / "eval/armswap/swap_views.json"
SHEETS = DATA_ROOT / "eval/armswap/swap_views_sheets"
TASKS = {"bowl": "ArmSwapPutInBowl-v1", "drawer": "ArmSwapCloseDrawer-v1"}
SHADER = "default"
POS_TOL_MM, ROT_TOL_DEG = 1.0, 0.5
PIX_TOL, PIX_FRAC = 2, 0.99
DILATE = 2
NEIGH = 7
SHEET_PAIRS = 8
FRANKA_EVERY = 10
CAMS = ("exterior", "wrist")
ARM_LINKS = {"base_link", "link1", "link2", "link3", "link4", "link5", "link6", "link7"}


def dilate(mask: np.ndarray, r: int) -> np.ndarray:
    from scipy.ndimage import binary_dilation

    return binary_dilation(mask, iterations=r) if r > 0 else mask


def rot_angle_deg(R1, R2) -> float:
    c = (np.trace(R1.T @ R2) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def load_episodes(task: str):
    import h5py

    p = pathlib.Path(os.environ["DG_TRAJ"]) / "armswap_expert" / TASKS[task] / f"expert_{task}"
    meta = json.loads(p.with_suffix(".json").read_text())
    f = h5py.File(p.with_suffix(".h5"), "r")
    eps = sorted(meta["episodes"], key=lambda e: e["seed"])
    return f, eps


def states_at(grp, t: int) -> dict:
    out = {}
    for k, v in grp.items():
        out[k] = states_at(v, t) if hasattr(v, "keys") else np.asarray(v[t])[None]
    return out


def make_env(task: str, robot: str):
    import gymnasium as gym

    import datagen.armswap.tasks  # noqa: F401

    return gym.make(TASKS[task], robot=robot, obs_mode="none", control_mode="pd_joint_pos",
                    sim_backend="physx_cpu", sensor_configs=dict(shader_pack=SHADER))


class GhostDriver:
    """Places the ghost from the Enlight's state (module docstring)."""

    def __init__(self, u):
        from bridge.adapters.franka import panda_flange_chain

        from datagen.armswap import cell

        self.u = u
        self.al = cell.alignment()
        self.fc = panda_flange_chain()
        self.q = cell.start_q_franka()

    def place(self) -> dict:
        from datagen.armswap import ghost as G

        u = self.u
        T_E_tcp = (u.agent.base_link.pose.inv() * u.agent.tcp_pose).to_transformation_matrix()[0].double().numpy()
        gap = float(u.agent.gripper_width[0])
        T_F_tcp = self.al.T_F_E @ T_E_tcp
        q, ok, pe, re = G.ghost_ik(self.fc, G.flange_target(T_F_tcp, gap, self.al.T_gc_tcp), self.q)
        if ok:
            self.q = q
        u.ghost.set_configuration(q, gap)
        Tp = u.ghost.pad_centre(q, gap)
        Tw = u.agent.tcp_pose.to_transformation_matrix()[0].double().numpy()
        return {"ik_ok": ok, "ik_pos_err_mm": 1000 * pe, "ik_rot_err_deg": float(np.degrees(re)),
                "pad_pos_err_mm": float(1000 * np.linalg.norm(Tp[:3, 3] - Tw[:3, 3])),
                "pad_rot_err_deg": rot_angle_deg(Tp[:3, :3], Tw[:3, :3]), "gap_mm": 1000 * gap, "q": q}


def light_picture(u, lv, mode: str):
    """The light camera's picture with the scene's visibility as in capture(mode)."""
    u._set_robot_visible(mode == "raw")
    (u.ghost.show if mode == "swapped" else u.ghost.hide)()
    try:
        u.scene.update_render(update_sensors=False, update_human_render_cameras=False)
        return lv.picture()
    finally:
        u._set_robot_visible(True)
        u.ghost.hide()


def frame_checks(u, im: dict, lv, light: dict) -> dict:
    from datagen.armswap import shadows as SH

    rid, gid = list(u.robot_seg_ids()), list(u.ghost_seg_ids())
    cd_e = SH.caster_depth(*light["raw"], rid, neigh=NEIGH)
    cd_g = SH.caster_depth(*light["swapped"], gid, neigh=NEIGH)
    border = {}
    for name, (s, seg), ids in (("enlight", light["raw"], rid), ("ghost", light["swapped"], gid)):
        c = np.isin(seg, ids)
        border[name] = int(c[:NEIGH].sum() + c[-NEIGH:].sum() + c[:, :NEIGH].sum() + c[:, -NEIGH:].sum())
    out = {"casters_at_light_window_border": border}
    for cam in CAMS:
        raw, sw, ab = (im[m][cam]["rgb"].astype(np.int16) for m in ("raw", "swapped", "absent"))
        m_e = np.isin(im["raw"][cam]["seg"], rid)
        m_g = np.isin(im["swapped"][cam]["seg"], gid)
        left = int(np.isin(im["swapped"][cam]["seg"], rid).sum())  # (b)
        valid = im["absent"][cam]["seg"] > 0
        P = SH.camera_points(u.scene.sensors[cam], im["absent"][cam]["position"])
        sh_e = SH.shadow_mask(lv, cd_e, P, valid)
        sh_g = SH.shadow_mask(lv, cd_g, P, valid)
        masks = dilate(m_e | m_g, DILATE)
        excl = masks | sh_e | sh_g
        diff = np.abs(raw - sw).max(-1) > PIX_TOL
        n_out = int((~excl).sum())
        same = 1.0 - float((diff & ~excl).sum()) / max(n_out, 1)
        # validation against the renderer, and remnants of the Enlight in the swapped image
        ch_e = (np.abs(raw - ab).max(-1) > PIX_TOL) & ~dilate(m_e, DILATE)
        ch_g = (np.abs(sw - ab).max(-1) > PIX_TOL) & ~dilate(m_g, DILATE)
        vis_g = sh_g & ~masks
        vis_e = sh_e & ~masks
        # intensity-based shadows (reported for comparison)
        sh_e0 = ((ab - raw).min(-1) > PIX_TOL) & ~m_e
        sh_g0 = ((ab - sw).min(-1) > PIX_TOL) & ~m_g
        excl0 = masks | sh_e0 | sh_g0
        same0 = 1.0 - float((diff & ~excl0).sum()) / max(int((~excl0).sum()), 1)
        out[cam] = {"enlight_px": int(m_e.sum()), "ghost_px": int(m_g.sum()), "enlight_ids_in_swapped": left,
                    "enlight_shadow_px": int(sh_e.sum()), "ghost_shadow_px": int(sh_g.sum()),
                    "compared_px": n_out, "same_fraction": same,
                    "enlight_changed_px": int(ch_e.sum()), "enlight_changed_outside_shadow_px": int((ch_e & ~sh_e).sum()),
                    "swapped_changed_px": int(ch_g.sum()), "remnant_px": int((ch_g & ~sh_g).sum()),
                    "ghost_shadow_visible_px": int(vis_g.sum()),
                    "ghost_shadow_visible_darkened_px": int((((ab - sw).max(-1) > PIX_TOL) & vis_g).sum()),
                    "enlight_shadow_visible_px": int(vis_e.sum()),
                    "enlight_shadow_visible_darkened_px": int((((ab - raw).max(-1) > PIX_TOL) & vis_e).sum()),
                    "intensity_same_fraction": same0, "intensity_compared_px": int((~excl0).sum())}
    return out


def grav_link_ids(u) -> list[int]:
    """Segmentation ids of the Grav (every link after link7: flange, Grav base, bars, fingers)."""
    return [int(l._objs[0].entity.per_scene_id) for l in u.agent.robot.links if l.name not in ARM_LINKS]


def winding_number(v: np.ndarray, f: np.ndarray, p: np.ndarray) -> float:
    """Generalised winding number of the triangle mesh (v, f) at point p (about 1 inside a closed mesh, 0 outside;
    van Oosterom and Strackee's solid angle per triangle)."""
    a, b, c = v[f[:, 0]] - p, v[f[:, 1]] - p, v[f[:, 2]] - p
    la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
    num = np.einsum("ij,ij->i", a, np.cross(b, c))
    den = la * lb * lc + np.einsum("ij,ij->i", a, b) * lc + np.einsum("ij,ij->i", b, c) * la + np.einsum("ij,ij->i", c, a) * lb
    return float(abs(np.sum(2.0 * np.arctan2(num, den)) / (4.0 * np.pi)))


def wrist_buildability(u) -> dict:
    """The wrist camera centre against the Grav's link meshes, at the current state (world frame)."""
    import sapien
    import trimesh

    from datagen.armswap import cell

    T_tcp = u.agent.tcp_pose.to_transformation_matrix()[0].double().numpy()
    p = (T_tcp @ cell.wrist_cam_tcp_cv())[:3, 3]  # camera centre (the mount pose of enlight_fl.py)
    rows = []
    for link in u.agent.robot.links:
        if link.name in ARM_LINKS:
            continue
        T_l = link.pose.to_transformation_matrix()[0].double().numpy()
        for obj in link._objs:
            rb = obj.entity.find_component_by_type(sapien.render.RenderBodyComponent)
            if rb is None:
                continue
            for shp in rb.render_shapes:
                for part in shp.parts:
                    v = np.asarray(part.get_vertices(), dtype=float)
                    f = np.asarray(part.get_triangles(), dtype=np.int64)
                    if len(v) == 0 or len(f) == 0:
                        continue
                    sc = np.asarray(shp.get_scale(), dtype=float)
                    Tsh = shp.local_pose.to_transformation_matrix()
                    vw = (T_l @ Tsh @ np.c_[v * sc, np.ones(len(v))].T).T[:, :3]
                    m = trimesh.Trimesh(vw, f, process=False)
                    wn = winding_number(vw, f, p)
                    pts, _ = trimesh.sample.sample_surface(m, 20000, seed=0)
                    dist = float(np.min(np.linalg.norm(np.vstack([pts, vw]) - p, axis=1)))
                    rows.append({"link": link.name, "inside": bool(wn > 0.5), "winding_number": float(wn),
                                 "watertight": bool(m.is_watertight), "dist_mm": 1000 * dist})
    rows.sort(key=lambda r: r["dist_mm"])
    p_tcp = (np.linalg.inv(T_tcp) @ np.r_[p, 1.0])[:3]
    return {"camera_in_grav_tcp_mm": (1000 * p_tcp).tolist(), "nearest": rows[:4],
            "inside_any_mesh": any(r["inside"] for r in rows)}


def franka_compare(u, uf, q: np.ndarray, gap: float, im_sw: dict) -> dict:
    """The Franka variant at the same scene state and at the ghost's configuration, against the swapped images."""
    import torch

    from datagen.armswap import franka_robotiq as FR

    se = u.scene.get_sim_state()
    sf = uf.scene.get_sim_state()
    st = {"actors": {k: v for k, v in se["actors"].items() if k in sf["actors"]},
          "articulations": {k: v for k, v in se["articulations"].items() if k in sf["articulations"] and k != uf.agent.robot.name}}
    uf.scene.set_sim_state(st)
    uf.agent.robot.set_qpos(torch.tensor(np.r_[q, FR.gripper_joint_qpos(gap)], dtype=torch.float32)[None])
    imf = uf.capture("raw", segmentation=True)
    fr_ids = list(uf.robot_seg_ids())
    out = {}
    for cam in CAMS:
        a, b = imf[cam]["rgb"].astype(np.int16), im_sw[cam]["rgb"].astype(np.int16)
        d = np.abs(a - b).max(-1) <= PIX_TOL
        mf = np.isin(imf[cam]["seg"], fr_ids)
        out[cam] = {"same_fraction": float(d.mean()), "same_fraction_in_franka_mask": float(d[mf].mean()) if mf.any() else None,
                    "franka_px": int(mf.sum())}
    rq = [int(l._objs[0].entity.per_scene_id) for l in uf.agent.robot.links if l.name not in {f"panda_link{i}" for i in range(9)}]
    out["robotiq_wrist_cover"] = float(np.isin(imf["wrist"]["seg"], rq).mean())
    return out


def sheet(pairs: list[tuple[int, dict]], title: str, path: pathlib.Path) -> None:
    from PIL import Image, ImageDraw

    w, h = 320, 180
    lab = 16
    W = 4 * w
    H = len(pairs) * (h + lab) + 24
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((6, 4), title + "   columns: raw exterior | swapped exterior | raw wrist | swapped wrist", fill=(0, 0, 0))
    y = 24
    for t, im in pairs:
        d.text((6, y + 2), f"step {t}", fill=(0, 0, 0))
        for k, (mode, cam) in enumerate((("raw", "exterior"), ("swapped", "exterior"), ("raw", "wrist"), ("swapped", "wrist"))):
            img.paste(Image.fromarray(im[mode][cam]["rgb"]), (k * w, y + lab))
        y += h + lab
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def wrist_offset_mm() -> dict:
    """Where the wrist camera sits relative to the ghost's flange, against DROID (fixed to the flange): the camera is
    fixed to grav_tcp with DROID's camera-to-grasp-centre geometry at the alignment's fixed grasp centre, while the
    ghost's pad centre (on grav_tcp) moves along the flange axis with the gap."""
    from datagen.armswap import cell, robotiq

    gc = float(cell.alignment().T_link8_gc[2, 3])
    return {"grasp_centre_m": gc, "open": 1000 * (float(robotiq.centre_from_flange(robotiq.GAP_OPEN)) - gc),
            "closed": 1000 * (float(robotiq.centre_from_flange(robotiq.GAP_CLOSED)) - gc)}


def run_task(task: str, max_episodes: int | None) -> dict:
    from datagen.armswap import shadows as SH

    f, eps = load_episodes(task)
    eps = eps[:max_episodes] if max_episodes else eps
    env = make_env(task, "enlight")
    envf = make_env(task, "franka")
    frames, per_ep, fr_rows = [], [], []
    build = None
    t_start = time.time()
    for ei, e in enumerate(eps):
        env.reset(**e["reset_kwargs"])
        envf.reset(**e["reset_kwargs"])
        u, uf = env.unwrapped, envf.unwrapped
        lv = SH.LightView(u)
        grp = f[f"traj_{e['episode_id']}"]["env_states"]
        n = len(grp["articulations"][u.agent.robot.name])
        drv = GhostDriver(u)
        picks = set(np.linspace(0, n - 1, SHEET_PAIRS).round().astype(int).tolist()) if ei == 0 else set()
        pairs = []
        for t in range(n):
            u.set_state_dict(states_at(grp, t))
            g = drv.place()
            light = {m: light_picture(u, lv, m) for m in ("raw", "swapped")}
            im = {m: u.capture(m, segmentation=True, position=(m == "absent")) for m in ("raw", "swapped", "absent")}
            row = {k: v for k, v in g.items() if k != "q"} | {"t": t, "seed": e["seed"], "checks": frame_checks(u, im, lv, light)}
            row["wrist_cover"] = {"grav": float(np.isin(im["raw"]["wrist"]["seg"], grav_link_ids(u)).mean()),
                                  "ghost_robotiq_in_swapped": float(np.isin(im["swapped"]["wrist"]["seg"], list(u.ghost_seg_ids())).mean())}
            if t % FRANKA_EVERY == 0:
                fc = franka_compare(u, uf, g["q"], g["gap_mm"] / 1000.0, im["swapped"])
                fr_rows.append(fc | {"seed": e["seed"], "t": t, "gap_mm": g["gap_mm"]})
            if build is None and t == 0:
                build = wrist_buildability(u)
            frames.append(row)
            if t in picks:
                pairs.append((t, {m: {c: {"rgb": im[m][c]["rgb"]} for c in CAMS} for m in ("raw", "swapped")}))
        if pairs:
            sheet(pairs, f"{TASKS[task]}  seed {e['seed']}  (first expert episode)", SHEETS / f"swap_{task}_seed{e['seed']}.png")
        per_ep.append({"seed": e["seed"], "frames": n})
        print(task, ei, e["seed"], n, round(time.time() - t_start, 1), flush=True)
    env.close()
    envf.close()
    f.close()

    def col(key, cam=None):
        return np.array([r["checks"][cam][key] for r in frames] if cam else [r[key] for r in frames], dtype=float)

    nfr = len(frames)
    res = {"episodes": per_ep, "frames": nfr, "neigh_texels": NEIGH,
           "a": {"pad_pos_err_mm_max": float(col("pad_pos_err_mm").max()), "pad_rot_err_deg_max": float(col("pad_rot_err_deg").max()),
                 "pad_pos_err_mm_median": float(np.median(col("pad_pos_err_mm"))),
                 "ik_failures": int(sum(not r["ik_ok"] for r in frames)),
                 "ik_failure_fraction": float(np.mean([not r["ik_ok"] for r in frames])),
                 "frames_over_tolerance": int(sum(r["pad_pos_err_mm"] > POS_TOL_MM or r["pad_rot_err_deg"] > ROT_TOL_DEG for r in frames))},
           "b": {cam: {"frames_with_enlight_ids": int((col("enlight_ids_in_swapped", cam) > 0).sum())} for cam in CAMS},
           "c": {}, "casters_at_light_window_border_frames": int(sum(
               sum(r["checks"]["casters_at_light_window_border"].values()) > 0 for r in frames))}
    for cam in CAMS:
        sf, s0 = col("same_fraction", cam), col("intensity_same_fraction", cam)
        ch_e, ch_eo = col("enlight_changed_px", cam), col("enlight_changed_outside_shadow_px", cam)
        ch_g, rem = col("swapped_changed_px", cam), col("remnant_px", cam)
        gv, gvd = col("ghost_shadow_visible_px", cam), col("ghost_shadow_visible_darkened_px", cam)
        ev, evd = col("enlight_shadow_visible_px", cam), col("enlight_shadow_visible_darkened_px", cam)
        res["c"][cam] = {
            "same_fraction_min": float(sf.min()), "same_fraction_median": float(np.median(sf)),
            "frames_below_0.99": int((sf < PIX_FRAC).sum()), "compared_px_median": float(np.median(col("compared_px", cam))),
            "compared_px_min": float(col("compared_px", cam).min()),
            "enlight_changed_px_total": int(ch_e.sum()), "enlight_changed_outside_geometric_shadow_px_total": int(ch_eo.sum()),
            "enlight_changed_covered_fraction": float(1 - ch_eo.sum() / max(ch_e.sum(), 1)),
            "swapped_changed_px_total": int(ch_g.sum()), "remnant_px_total": int(rem.sum()), "remnant_px_max": int(rem.max()),
            "frames_with_remnant_px": int((rem > 0).sum()),
            "ghost_shadow_visible_px_median": float(np.median(gv)),
            "ghost_shadow_visible_darkened_fraction": float(gvd.sum() / max(gv.sum(), 1)),
            "enlight_shadow_visible_darkened_fraction": float(evd.sum() / max(ev.sum(), 1)),
            "frames_with_visible_ghost_shadow_darkened": int((gvd > 0).sum()),
            "intensity_shadows": {"same_fraction_min": float(s0.min()), "same_fraction_median": float(np.median(s0)),
                           "frames_below_0.99": int((s0 < PIX_FRAC).sum())}}
    res["ghost_vs_franka"] = {cam: {"same_fraction_median": float(np.median([r[cam]["same_fraction"] for r in fr_rows])),
                                    "same_fraction_min": float(np.min([r[cam]["same_fraction"] for r in fr_rows])),
                                    "same_fraction_in_franka_mask_median": float(np.median([r[cam]["same_fraction_in_franka_mask"]
                                                                                           for r in fr_rows if r[cam]["same_fraction_in_franka_mask"] is not None]))}
                              for cam in CAMS} | {"frames": len(fr_rows)}
    res["wrist_cover"] = {"grav_in_raw": float(np.mean([r["wrist_cover"]["grav"] for r in frames])),
                          "robotiq_in_swapped": float(np.mean([r["wrist_cover"]["ghost_robotiq_in_swapped"] for r in frames])),
                          "robotiq_on_franka": float(np.mean([r["robotiq_wrist_cover"] for r in fr_rows]))}
    res["wrist_offset_mm"] = wrist_offset_mm()
    res["wrist_camera_buildability"] = build
    res["sheet"] = str(SHEETS / f"swap_{task}_seed{per_ep[0]['seed']}.png")
    res["runtime_s"] = round(time.time() - t_start, 1)
    res["pass"] = {"a": bool(res["a"]["frames_over_tolerance"] == 0 and res["a"]["ik_failure_fraction"] < 0.01),
                   "b": bool(all(v["frames_with_enlight_ids"] == 0 for v in res["b"].values())),
                   "c": bool(all(v["frames_below_0.99"] == 0 for v in res["c"].values())),
                   "d": (SHEETS / f"swap_{task}_seed{per_ep[0]['seed']}.png").exists()}
    pathlib.Path(OUT.parent / f"swap_views_frames_{task}.json").write_text(json.dumps({"frames": frames, "franka": fr_rows}))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="all")
    ap.add_argument("--max_episodes", type=int, default=None)
    args = ap.parse_args()
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for task in (["bowl", "drawer"] if args.task == "all" else [args.task]):
        res[task] = run_task(task, args.max_episodes)
        res["shader"] = SHADER
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v for k, v in res[task].items() if k != "episodes"}, indent=1))


if __name__ == "__main__":
    main()
