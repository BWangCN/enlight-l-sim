"""The arm-swap pages: a full page, a lite page, and the checks of both.

    python -m datagen.armswap.page [--name armswap_page] [--sync replan]  # both pages, then the checks
    python -m datagen.armswap.page --name armswap_page --checks-only      # the checks only

Inputs: the clips of datagen/armswap/clips.py ($DG/gallery/armswap_clips/: episode clips and the open-loop clips), the
tables of analyze.py ($DATA_ROOT/eval/armswap/results.json, and the runner's episode files under runs/) and of
open_loop.py (open_loop.json), the further tables of datagen/armswap/summary.py, and the still sheets in
$DG/gallery/<name>/sheets/ (python -m datagen.armswap.clips sheets --sheet-dir $DG/gallery/<name>/sheets).
- Full page: $DG/gallery/<name>/index.html. Clips beside it in clips/ (hard links, or copies where a hard link is not
  possible): the first FULL_SEEDS seeds of every model/task pair (the oracle pairs included) and the open-loop clip of
  each task; the still sheets; every table.
- Lite page: $DG/gallery/<name>/gallery_lite.html, one self-contained file of at most LITE_MAX_BYTES (15 000 000 bytes).
  The same text and tables; the two open-loop clips; then episode clips filled in seed order: the first seed of every
  pair, then the second, and so on, until the following clip does not fit within the limit. Clips are embedded as
  data: URIs, re-encoded at LITE_SCALE and CRF LITE_CRF (kept in $DG/gallery/armswap_lite_clips/); the page loads
  nothing else.
- B and C are shown in the sync given by --sync (runner.py; default replan, the sync of the model runs).
Checks, the same as those of the case gallery's pages (datagen/gallery/checks.py), on these pages: the lite page within
the size limit; nothing on it refers to another host or file; every pair (oracle pairs included) has at least one clip
on it; every clip of both pages is H.264, yuv420p, 15 frames per second, has the expected frame count and decodes to the
end without an error; a text search of both pages and of the bytes of every clip finds none of the machine terms of
datagen.gallery.checks.sensitive_terms() (no host name, user name, absolute path or GPU name). The pages are not opened
in a browser. Writes $DG/gallery/<name>/checks.json.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import pathlib
import re
import tempfile

import numpy as np

from datagen.armswap import summary as S
from datagen.gallery.page import CSS, LITE_MAX_BYTES, b64len, link_or_copy, transcode

DG = pathlib.Path(os.environ.get("DG", ""))
DATA_ROOT = pathlib.Path(os.environ.get("DATA_ROOT", ""))
EVAL = DATA_ROOT / "eval" / "armswap"
CLIPS = DG / "gallery" / "armswap_clips"
PAGE_NAME = "armswap_page"  # the pages' folder under $DG/gallery/
TITLE = "Enlight L in simulation: arm swap, what the model sees and what happens"
MODELS = ["pi05_droid", "pi05_droid_jointpos_polaris", "oracle_velocity", "oracle_position"]
TASKS = ["bowl", "drawer"]
FULL_SEEDS = 10
SEED0 = 30000000
LITE_SCALE, LITE_CRF = 0.75, 30
DESCRIPTION = ("Video gallery and result tables of a robot-arm simulation: two vision-language-action models drive a "
               "simulated Franka arm, and through a bridge an Enlight L arm whose camera images show a drawn Franka in "
               "its place. Each clip plays one whole episode, the images the model received above and a third-person "
               "view below, in three time-aligned columns.")
MODEL_TEXT = {
    "pi05_droid": "pi05_droid: openpi's pi0.5 for DROID, joint velocities",
    "pi05_droid_jointpos_polaris": "pi05_droid_jointpos_polaris: openpi's pi0.5 for DROID, absolute joint positions",
    "oracle_velocity": "scripted oracle, joint-velocity commands: uses the true scene, sees no image",
    "oracle_position": "scripted oracle, joint-position commands: uses the true scene, sees no image"}
LADDER = {"bowl": ["reached", "grasped", "lifted", "in_bowl", "released_at_rest", "success"],
          "drawer": ["touched", "moved", "closed", "success"]}
EXTRA_CSS = """
.cols3{font-size:13px}.k{font-variant-numeric:tabular-nums}.pair{margin-top:30px}
figure.ep{padding:8px 8px 10px}figure.ep video{max-height:80vh;object-fit:contain}
.sm{font-size:12px;color:var(--muted)}
"""


def esc(x) -> str:
    return html.escape(str(x), quote=True)


def fmt(x, nd: int = 1) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:.{nd}f}"


def ci(d: dict | None, scale: float = 1.0, nd: int = 2) -> str:
    if not d:
        return "–"
    lo, hi = d["ci"]
    return f"{scale * d['mean']:+.{nd}f} [{scale * lo:+.{nd}f}, {scale * hi:+.{nd}f}]"


def kn(c: dict | None) -> str:
    return f"{c['success']}/{c['n']}" if c else "–"


def how_to_read(sync: str) -> str:
    lines = [
        "<b>A</b>: DROID's robot (a Franka with a Robotiq gripper) does the task, and the model sees it. <b>B</b>: the "
        "Enlight L with the Grav does it through the bridge, and the model sees swapped images: Enlight hidden, a Franka "
        "ghost drawn at its tool. <b>C</b>: as B, but the model sees the Enlight.",
        "The ghost is a drawing without physics (no collision, no dynamics).",
        "Both models are openpi checkpoints trained on DROID; the rendered images of this simulation differ from DROID's "
        "camera images, so A, their own robot in this simulation, is the reference: compare B and C with A.",
        "A clip, per condition: above, the two 224 × 224 images exactly as the model received them; below, what happened; "
        "under it, the task's ladder and the gripper command over time.",
        f"Success = the task's predicate held 5 steps within 450 steps (30 s at 15 Hz). B and C: sync = {esc(sync)}. "
        "Seeds in order, none picked.",
        "The Enlight stands on a 0.18 × 0.18 × 0.015 m pad on the table (the table_pad cell). A 20 N contact-force limit "
        "is on for both robots.",
    ]
    return "<ol class='howto'>" + "".join(f"<li>{x}</li>" for x in lines) + "</ol>"


def load_json(p: pathlib.Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


# ------------------------------------------------------------------------------------------------ tables
def table(head: list[str], rows: list[list[str]], num_from: int = 1) -> str:
    th = "".join(f"<th>{h}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td class='num'>{c}</td>" if i >= num_from else f"<td>{c}</td>"
                                    for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f"<div class='scroll'><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>"


def main_table(res: dict, sync: str) -> str:
    rows = []
    for m in MODELS[:2]:
        for t in TASKS:
            d = res.get("models", {}).get(m, {}).get(t)
            if not d:
                continue
            A, B, C = d.get("A"), d.get(f"B_{sync}"), d.get(f"C_{sync}")
            p = d.get("paired", {})
            e1 = lambda c: fmt(c["e1"]["median_3d_mm"] / 10) if c and c.get("e1") and c["e1"]["median_3d_mm"] is not None else "–"
            e3 = lambda c: fmt(c["e3"]["median_mm"] / 10) if c and c.get("e3") and c["e3"]["median_mm"] is not None else "–"
            e2 = lambda c, k: fmt(c["e2"][k]["median_mm"] / 10, 2) if c and c.get("e2", {}).get(k) else "–"
            rows.append([f"{esc(m)}<br><span class='sm'>{t}</span>", kn(A), kn(B), kn(C),
                         ci(p.get(f"B-C_{sync}", {}).get("success_diff")), ci(p.get(f"A-B_{sync}", {}).get("success_diff")),
                         " / ".join([e1(A), e1(B), e1(C)]) if t == "bowl" else "–",
                         " / ".join([e3(A), e3(B), e3(C)]) if t == "bowl" else "–",
                         " / ".join([e2(B, "free"), e2(B, "near")]), " / ".join([e2(C, "free"), e2(C, "near")])])
    return table(["model, task", "success A", "success B", "success C", "B − C (rate) [95% CI]", "A − B (rate) [95% CI]",
                  "E1 median, cm<br>A / B / C", "E3 median, cm<br>A / B / C", "E2 median B, cm<br>free / near",
                  "E2 median C, cm<br>free / near"], rows)


def oracle_table(res: dict) -> str:
    rows = []
    for m in MODELS[2:]:
        for t in TASKS:
            d = res.get("models", {}).get(m, {}).get(t)
            if not d:
                continue
            for c in ("A", "B_threshold", "B_replan"):
                x = d.get(c)
                if not x:
                    continue
                e1 = x.get("e1") or {}
                e3 = x.get("e3") or {}
                e2 = x.get("e2", {}).get("all") or {}
                rows.append([f"{esc(m)}<br><span class='sm'>{t}</span>", c.replace("_", ", sync "), kn(x),
                             f"{fmt(e1.get('median_3d_mm'))} / {fmt(e1.get('p90_3d_mm'))}" if t == "bowl" else "–",
                             f"{fmt(e3.get('median_mm'))} / {fmt(e3.get('p90_mm'))}" if t == "bowl" else "–",
                             f"{fmt(e2.get('median_mm'))} / {fmt(e2.get('p90_mm'))}" if e2 else "–",
                             str(x["counts"].get("clipped_commands", "–")), str(x["counts"].get("force_limit_steps", "–"))])
    return table(["oracle, task", "condition", "success", "E1 mm, median / p90", "E3 mm, median / p90",
                  "E2 mm, median / p90", "clipped commands", "force-limit steps"], rows, num_from=2)


def ladder_table(res: dict, sync: str) -> str:
    rows = []
    for m in MODELS:
        for t in TASKS:
            d = res.get("models", {}).get(m, {}).get(t)
            if not d:
                continue
            conds = ["A", f"B_{sync}"] + ([f"C_{sync}"] if not m.startswith("oracle") else [])
            for c in conds:
                x = d.get(c)
                if x:
                    rows.append([f"{esc(m)}, {t}", c.split("_")[0], str(x["n"]),
                                 " → ".join(f"{r.replace('_', ' ')} {x['ladder'][r]}" for r in LADDER[t])])
    return table(["model, task", "condition", "episodes", "episodes reaching each rung"], rows, num_from=2)


COUNT_KEYS = [("clipped_commands", "clipped commands (translation step / rotation step / workspace)"), ("enlight_ik_failures", "Enlight IK failures"),
              ("joint_rate_limited", "joint-rate-limited steps"), ("ghost_ik_failures", "ghost-IK failures"), ("force_limit_steps", "force-limit steps"),
              ("force_limit_episodes", "episodes with force-limit steps"), ("resyncs", "resyncs"),
              ("left_work_area_object", "object left the work area"), ("left_work_area_bowl", "bowl left the work area")]


def counts_table(res: dict, sync: str) -> str:
    rows = []
    for m in MODELS:
        for t in TASKS:
            d = res.get("models", {}).get(m, {}).get(t)
            if not d:
                continue
            conds = ["A", f"B_{sync}"] + ([f"C_{sync}"] if not m.startswith("oracle") else [])
            for c in conds:
                x = d.get(c)
                if x:
                    k = x["counts"]
                    kd = k.get("clip_kinds") or {}
                    cells = [str(k.get(key, "–")) for key, _ in COUNT_KEYS]
                    if kd:
                        cells[0] += (f" ({kd.get('translation_step', 0)} / {kd.get('rotation_step', 0)} / "
                                     f"{kd.get('workspace', 0)})")
                    rows.append([f"{esc(m)}, {t}", c.split("_")[0], str(x["n"])] + cells)
    return table(["model, task", "condition", "episodes"] + [h for _, h in COUNT_KEYS], rows, num_from=2)


def open_loop_table(ol: dict) -> str:
    rows = []
    for t, tr in ol.get("tasks", {}).items():
        ref = tr["references"]
        zero, cv = ref["zero_motion"], ref["constant_velocity"]
        for m, r in tr["models"].items():
            d = lambda k: f"{r[k]['cos_diff_mean']:+.3f} [{r[k]['cos_diff_ci'][0]:+.3f}, {r[k]['cos_diff_ci'][1]:+.3f}]"
            rows.append([f"{esc(m)}<br><span class='sm'>{t}</span>", f"{tr['moving_windows']} / {tr['points']}"]
                        + [fmt(r[k]["cos_mean"], 3) for k in ("raw", "swapped", "grey")] + [fmt(cv["cos_mean"], 3)]
                        + [" / ".join(fmt(r[k]["dist8_median_mm"]) for k in ("raw", "swapped", "grey")),
                           f"{fmt(zero['dist8_median_mm'])} / {fmt(cv['dist8_median_mm'])}"]
                        + [" / ".join(fmt(r[k]["gripper_agree"], 2) for k in ("raw", "swapped", "grey")),
                           fmt(zero["gripper_agree"], 2)]
                        + [d("raw-swapped"), d("swapped-grey")])
    return table(["model, task", "windows (cos / all)", "cos raw", "cos swapped", "cos grey", "cos const. vel.",
                  "step-8 mm, median<br>raw / swapped / grey", "step-8 mm<br>zero / const. vel.",
                  "gripper agreement<br>raw / swapped / grey", "gripper held", "cos raw − swapped [95% CI]",
                  "cos swapped − grey [95% CI]"], rows)


# ------------------------------------------------------------------------------------------------ clips
def clip_list() -> dict[tuple[str, str], list[dict]]:
    out = {}
    for m in MODELS:
        for t in TASKS:
            infos = []
            for s in range(SEED0, SEED0 + FULL_SEEDS):
                p = CLIPS / f"{m}_{t}_{s}.json"
                if p.exists():
                    infos.append(json.loads(p.read_text()))
            if infos:
                out[(m, t)] = infos
    return out


def open_loop_clips() -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(CLIPS.glob("open_loop_*.json"))]


def caption(info: dict, sync: str) -> str:
    runs = EVAL / "runs" / info["model"] / info["task"]
    parts = []
    for c in info["conds"]:
        r = load_json(runs / c / f"seed{info['seed']}.json")
        if not r:
            continue
        reached = [k for k in LADDER[info["task"]] if r["ladder"].get(k) is not None]
        s = f"<b>{c.split('_')[0]}</b>: " + (f"success at step {r['success_step']}" if r["success"] else
                                                 f"no success; furthest rung: {reached[-1].replace('_', ' ') if reached else 'none'}")
        s += f"; closest tool-to-target {100 * r['min_tool_to_target_m']:.1f} cm"
        if info["task"] == "bowl" and r.get("e1"):
            s += f"; E1 {100 * r['e1']['dist_3d_m']:.1f} cm" + (" (no attempt: smallest distance)" if r["e1"].get("marked_min") else "")
        parts.append(s)
    seed = info["seed"]
    prompt = load_json(runs / "A" / f"seed{seed}.json").get("prompt", "")
    return f"seed {seed} · {esc(info['task'])} · prompt “{esc(prompt)}”<br>" + "<br>".join(parts)


def video_tag(src: str) -> str:
    return f"<video controls muted playsinline preload='metadata' src='{src}'></video>"


def md_to_html(md: str) -> str:
    """The markdown that datagen/armswap/summary.py prints (### headings, pipe tables, paragraphs, **bold**) as HTML."""
    out, rows = [], []

    def inline(x: str) -> str:
        return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc(x))

    def flush() -> None:
        if rows:
            body = [r for r in rows if not re.fullmatch(r"\|(\s*-+\s*\|)+", r.replace(" ", ""))]
            cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in body]
            out.append("<div class='scroll'><table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in cells[0])
                       + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>"
                                                         for r in cells[1:]) + "</tbody></table></div>")
            rows.clear()

    for line in md.splitlines():
        if line.startswith("|"):
            rows.append(line)
            continue
        flush()
        if line.startswith("### "):
            out.append(f"<h4>{inline(line[4:])}</h4>")
        elif line.strip():
            out.append(f"<p class='note'>{inline(line)}</p>")
    flush()
    return "".join(out)


def build(name: str, sync: str) -> dict:
    out = DG / "gallery" / name
    (out / "clips").mkdir(parents=True, exist_ok=True)
    res = load_json(EVAL / "results.json")
    ol = load_json(EVAL / "open_loop.json")
    pairs = clip_list()
    olc = open_loop_clips()
    # full page files
    for f in [*(CLIPS / f"{i['name']}.mp4" for infos in pairs.values() for i in infos), *(CLIPS / f"{i['name']}.mp4" for i in olc)]:
        link_or_copy(f, out / "clips" / f.name)
    sheets = sorted((out / "sheets").glob("*.png")) if (out / "sheets").exists() else []
    S.SYNC = sync
    more_tables = [("The main table", S.main_table), ("The oracle: every table", S.oracle),
                   ("The models: every table", S.models),
                   ("Drawer task: where the force-limit steps fall", S.drawer_press),
                   ("The Enlight's joint speeds", S.joint_speeds),
                   ("The cell: the Enlight's base offset, the grasp centre, the reach maps", S.cell)]
    more_html = "".join(f"<h4>{esc(t)}</h4>" + md_to_html(fn()) for t, fn in more_tables)
    b_success = S.oracle_b_success(res)

    def page(lite: bool, embed: dict[str, str]) -> str:
        nav = ["<a href='#how'>How to read</a>", "<a href='#tables'>Tables</a>", "<a href='#open-loop'>Open loop</a>"]
        nav += [f"<a href='#{m}-{t}'>{esc(m)}, {t}</a>" for (m, t) in pairs]
        h = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
             f"content='width=device-width,initial-scale=1'><title>{esc(TITLE)}</title><meta name='description' "
             f"content='{esc(DESCRIPTION)}'><style>{CSS}{EXTRA_CSS}</style>"
             f"</head><body><main><h1>{esc(TITLE)}</h1>"]
        h.append("<p class='muted'>" + ("Lite page: one self-contained file; episode clips in seed order (the first seed of "
                                        "every model and task, then the second, …) up to 15 MB. The full page has the "
                                        "first 10 seeds of every pair." if lite else
                                        "Full page: the first 10 seeds of every model/task pair, and all tables.") + "</p>")
        h.append(f"<nav>{''.join(nav)}</nav>")
        h.append(f"<h2 id='how'>How to read this page</h2><div class='panel'>{how_to_read(sync)}</div>")
        h.append("<h2 id='tables'>Tables</h2>")
        seeds = res.get("seeds", [0, 1])
        h.append(f"<h3>Models, conditions A, B, C (sync = {esc(sync)}): seeds {seeds[0]}–{seeds[1] - 1}</h3>"
                 "<p class='note'>Success k/n; B − C and A − B: paired differences of the success rate "
                 "over seeds, bootstrap 95% interval. E1: miss at the first grasp attempt (grasp centre to object centre, "
                 "3-D). E3: object to bowl centre, horizontal, when the object is let go. E2: virtual-Franka vs Enlight "
                 "grasp centre, pooled over steps, free motion and within 10 cm of the target.</p>")
        h.append(main_table(res, sync))
        h.append("<h3>The oracle (no images): condition A and condition B's control path, both syncs</h3>")
        if b_success:
            h.append("<p class='note'>The oracle's successes in B, summed over both tasks and both action forms: "
                     + "; ".join(f"sync {esc(s)} {k}/{n}" for s, (k, n) in b_success.items()) + ".</p>")
        h.append(oracle_table(res))
        h.append("<h3>Stage ladders</h3>" + ladder_table(res, sync))
        h.append("<h3>Counts</h3><p class='note'>Clipped commands (steps the safety envelope changed), Enlight IK failures, "
                 "ghost-IK failures, force-limit activations (steps), resyncs of the virtual Franka, and episodes in which "
                 "an object or a bowl left the work area.</p>" + counts_table(res, sync))
        h.append("<h3 id='all-tables'>More tables</h3><p class='note'>Printed by datagen/armswap/summary.py from the same "
                 "result files.</p>" + more_html)
        h.append("<h2 id='open-loop'>Open loop on expert episodes</h2><p class='note'>The Enlight runs the analytical "
                 "generator (20 episodes per task). Every 8th step each model is queried with the raw, the swapped and "
                 "uniform grey images (same joint angles and instruction). Its chunk becomes a Franka tip path (the "
                 "bridge's response model), compared with the expert's tip path over the following 8 steps: cosine of "
                 "the two displacements (windows where the expert moves at least 5 mm), step-8 distance, gripper "
                 "agreement.</p>")
        h.append(open_loop_table(ol))
        h.append("<div class='grid'>")
        for i in olc:
            src = embed.get(i["name"]) if lite else f"clips/{i['name']}.mp4"
            if src:
                h.append(f"<figure id='{i['name']}'>{video_tag(src)}<figcaption>{esc(i['task'])}, expert seed {i['seed']}: "
                         "raw (left) and swapped (right); in each, the exterior image above the wrist image, as the models "
                         "received them but enlarged 2× without smoothing and without the letterbox bars; white = the "
                         "expert's tip path over the following 8 steps; orange = pi05_droid's predicted path, blue = "
                         "pi05_droid_jointpos_polaris's, each from that image set; each query is held for its 8 steps."
                         "</figcaption></figure>")
        h.append("</div>")
        for (m, t), infos in pairs.items():
            h.append(f"<h2 class='pair' id='{m}-{t}'>{esc(MODEL_TEXT.get(m, m))} · {t}</h2>")
            shown = [(i, embed.get(i["name"]) if lite else f"clips/{i['name']}.mp4") for i in infos]
            if lite:
                n_full = len(infos)
                shown = [x for x in shown if x[1]]
                h.append(f"<p class='note'>{len(shown)} of the {n_full} clips of the full page (seed order).</p>")
            h.append("<div class='grid' style='grid-template-columns:1fr'>")
            for i, src in shown:
                h.append(f"<figure class='ep' id='{m}-{t}-{i['seed']}'>{video_tag(src)}<figcaption>{caption(i, sync)}"
                         "</figcaption></figure>")
            h.append("</div>")
        if not lite and sheets:
            h.append("<h2 id='sheets'>Still sheets</h2><div class='grid'>" + "".join(
                f"<figure><img style='width:100%' src='sheets/{p.name}' alt='{esc(p.stem)}'><figcaption>{esc(p.stem)}"
                "</figcaption></figure>" for p in sheets) + "</div>")
        h.append("</main></body></html>")
        return "".join(h)

    (out / "index.html").write_text(page(False, {}))
    # lite page: re-encode, then fill
    lite_dir = DG / "gallery" / "armswap_lite_clips"
    lite_dir.mkdir(parents=True, exist_ok=True)
    order = [i["name"] for i in olc]
    for k in range(FULL_SEEDS):
        for infos in pairs.values():
            if k < len(infos):
                order.append(infos[k]["name"])
    embed, used = {}, 0
    base = len(page(True, {}).encode())
    for nm in order:
        dst = lite_dir / f"{nm}.mp4"
        if not dst.exists() or dst.stat().st_mtime < (CLIPS / f"{nm}.mp4").stat().st_mtime:
            transcode(CLIPS / f"{nm}.mp4", dst, LITE_CRF, LITE_SCALE)
        n = b64len(dst.stat().st_size) + len("data:video/mp4;base64,") + 400  # the figure's caption and markup
        if base + used + n > LITE_MAX_BYTES:
            break
        embed[nm] = "data:video/mp4;base64," + base64.b64encode(dst.read_bytes()).decode()
        used += n
    lite = page(True, embed)
    while len(lite.encode()) > LITE_MAX_BYTES and embed:  # the estimate above was short: drop the last clip
        embed.pop(list(embed)[-1])
        lite = page(True, embed)
    (out / "gallery_lite.html").write_text(lite)
    info = {"full_clips": len(list((out / "clips").glob("*.mp4"))), "lite_clips": len(embed), "lite_bytes": len(lite.encode()),
            "lite_order_first_left_out": next((nm for nm in order if nm not in embed), None), "sync": sync}
    print(json.dumps(info), flush=True)
    return info


# ------------------------------------------------------------------------------------------------ checks
def checks(name: str) -> dict:
    from datagen.gallery.checks import probe, sensitive_terms

    out = DG / "gallery" / name
    page = (out / "gallery_lite.html").read_text()
    uris = re.findall(r"src='data:video/mp4;base64,([A-Za-z0-9+/=]+)'", page)
    ids = re.findall(r"<figure (?:class='ep' )?id='([^']+)'><video", page)
    no_data = re.sub(r"data:video/mp4;base64,[A-Za-z0-9+/=]+", "DATA", page)
    refs = re.findall(r"(?:src|href)\s*=\s*['\"]?(?!DATA|#)([^'\" >]+)", no_data)
    ext = refs + re.findall(r"url\(|@import|https?://|<link\b|<script\b[^>]*\bsrc", no_data)
    frames = {}
    for p in CLIPS.glob("*.json"):
        i = json.loads(p.read_text())
        frames[i["name"]] = i["frames"]
    id_to_name = {}
    for (m, t), infos in clip_list().items():
        for i in infos:
            id_to_name[f"{m}-{t}-{i['seed']}"] = i["name"]
    for i in open_loop_clips():
        id_to_name[i["name"]] = i["name"]
    present = {(m, t): any(x.startswith(f"{m}-{t}-") for x in ids) for (m, t) in clip_list()}
    terms = sensitive_terms()
    hits = {}
    low = no_data.lower()
    for t in terms:
        if t.lower() in low:
            hits[t] = low.count(t.lower())
    probes_lite = []
    with tempfile.TemporaryDirectory(dir=str(DG / "gallery")) as td:
        for cid, b in zip(ids, uris):
            raw = base64.b64decode(b)
            for t in terms:
                if t.encode() in raw:
                    hits[f"{t} (inside lite clip {cid})"] = 1
            p = pathlib.Path(td) / f"{cid}.mp4"
            p.write_bytes(raw)
            probes_lite.append({"clip": cid, **probe(p, frames.get(id_to_name.get(cid)))})
    probes_full = [{"clip": f.stem, **probe(f, frames.get(f.stem))} for f in sorted((out / "clips").glob("*.mp4"))]
    full = (out / "index.html").read_text()
    full_refs = re.findall(r"(?:src|href)\s*=\s*['\"]?(?!#)([^'\" >]+)", full)
    full_bad = [x for x in full_refs if not (x.startswith("clips/") or x.startswith("sheets/"))]
    full_missing = [x for x in full_refs if (x.startswith("clips/") or x.startswith("sheets/")) and not (out / x).exists()]
    full_low = full.lower()
    full_hits = {t: full_low.count(t.lower()) for t in terms if t.lower() in full_low}
    for f in sorted((out / "clips").glob("*.mp4")):
        raw = f.read_bytes()
        full_hits.update({f"{t} (inside {f.name})": 1 for t in terms if t.encode() in raw})
    size = len(page.encode())
    res = {"lite_bytes": size, "lite_max_bytes": LITE_MAX_BYTES, "within_limit": size <= LITE_MAX_BYTES,
           "lite_clips": len(uris), "external_references": ext[:20], "pairs_without_clip": [f"{m}/{t}" for (m, t), v in present.items() if not v],
           "lite_clips_ok": sum(p["ok"] for p in probes_lite), "lite_clips_bad": [p for p in probes_lite if not p["ok"]],
           "full_clips": len(probes_full), "full_clips_ok": sum(p["ok"] for p in probes_full),
           "full_clips_bad": [p for p in probes_full if not p["ok"]], "full_page_other_refs": full_bad[:20],
           "full_page_missing_files": full_missing[:20], "terms_searched": len(terms), "lite_hits": hits,
           "full_hits": full_hits, "browser": "not opened in a browser"}
    res["page_pass"] = (res["within_limit"] and not ext and not res["pairs_without_clip"] and not res["lite_clips_bad"]
                        and not res["full_clips_bad"] and not full_bad and not full_missing and len(uris) == len(ids))
    res["machine_details_pass"] = not hits and not full_hits
    res["pass"] = res["page_pass"] and res["machine_details_pass"]
    (out / "checks.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("lite_bytes", "lite_clips", "full_clips", "full_clips_ok", "lite_clips_ok",
                                          "pairs_without_clip", "external_references", "lite_hits", "full_hits",
                                          "page_pass", "machine_details_pass", "pass")}, indent=1), flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=PAGE_NAME, help="the pages' folder under $DG/gallery/")
    ap.add_argument("--sync", default="replan", choices=["threshold", "replan"], help="the sync of B and C (runner.py)")
    ap.add_argument("--checks-only", action="store_true", help="only the checks of pages built before")
    args = ap.parse_args()
    if not args.checks_only:
        build(args.name, args.sync)
    checks(args.name)


if __name__ == "__main__":
    main()
