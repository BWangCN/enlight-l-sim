#!/usr/bin/env python3
"""The case gallery's two pages, from one generator.

- Full: $DG/gallery/<name>/index.html with every selected clip as a file beside it (clips/, hard links to the rendered
  clips of $DG/gallery/clips/, or copies where a hard link is not possible).
- Lite: one self-contained file, $DG/gallery/<name>/gallery_lite.html. Clips are embedded as data: URIs (H.264,
  yuv420p); the page loads nothing else. At most LITE_MAX_BYTES and LITE_MAX_CLIPS clips, filled in this order:
  (1) one clip for every run and class; (2) a second clip for every failure class of the bowl policies, P2 first, then
  S3, S4 and I2; (3) P2's first 4 in seed order; (4) a third clip for P2's failure classes; (5) second clips for the
  failure classes of the drawer runs; (6) everything else in run order. Filling stops at the first clip that does not
  fit. The clips are the full page's files unless (1) alone does not fit; then they are re-encoded at a lower bitrate
  (higher CRF), then smaller.
Contents: how to read the page (two cautions), the summary table, the sections (bowl: P2, S3, S4, I2, M3, M2; drawer:
P1, S1, S2, I1, M1; then X1) with class bars, one plain sentence and the exact rule per class, and the clips grouped by
class, the "first 4 in seed order" row first; under each clip its seed, length, first success step, tags and the
rule-based line. No host name, user name, absolute path or GPU name on either page (datagen/gallery/checks.py searches
both).
Inputs: the selection ($DG/gallery/gallery_index.json, datagen/gallery/select.py), the summary
($DG/gallery/summary.json, datagen/gallery/summary.py), the clips and render logs ($DG/gallery/clips/ and
$DG/gallery/render/, datagen/gallery/render.py) and, where present, $DG_LOGS/gallery/received_vs_rerendered.json
(datagen/gallery/received_vs_rerendered.py). Also writes $DG/gallery/<name>/lite_build.json (what the lite page holds).
Usage: $DG_PY datagen/gallery/page.py [--index $DG/gallery/gallery_index.json] [--name case_page]
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import pathlib
import re
import shutil
import subprocess

from datagen.gallery.classify import SUCCESS_CLASSES
from datagen.gallery.runs import ORDER, RUNS, dg, logs
from datagen.gallery.select import default_index

LITE_MAX_BYTES = 15_000_000  # 15 MB (decimal megabytes)
LITE_MAX_CLIPS = 150
PAGE_NAME = "case_page"  # the pages' folder under $DG/gallery/
TITLE = "Enlight L in simulation: success and failure cases"
BOWL_RUNS = ["P2", "S3", "S4", "I2", "M3", "M2"]
DRAWER_RUNS = ["P1", "S1", "S2", "I1", "M1"]
BOWL_POLICIES = ["P2", "S3", "S4", "I2"]  # fill group (2) of the lite page
# the run names of docs/OVERVIEW.md
NAME = {
    "M1": "Analytical generator, close drawer",
    "M2": "Analytical generator, put in bowl (ten YCB objects)",
    "M3": "Analytical generator, put in bowl (cube)",
    "P1": "PPO, close drawer",
    "P2": "PPO, put in bowl (cube)",
    "X1": "PPO roll-outs and smoothness filter, close drawer",
    "S1": "Diffusion Policy, state input, close drawer, training seed 1",
    "S2": "Diffusion Policy, state input, close drawer, training seed 2",
    "S3": "Diffusion Policy, state input, put in bowl (cube), training seed 1",
    "S4": "Diffusion Policy, state input, put in bowl (cube), training seed 2",
    "I1": "Diffusion Policy, image input, close drawer",
    "I2": "Diffusion Policy, image input, put in bowl (cube)",
}
WHAT = {
    "analytical": "the analytical generator, the script that made the demonstrations",
    "ppo": "a PPO policy, trained by reinforcement learning on the simulator's state, deterministic",
    "dp": "a Diffusion Policy that learned to copy 500 scripted demonstrations; it outputs the joint targets that the "
          "generator commanded",
    "x1": "P1's policy on the CPU simulator, run to build the drawer dataset",
}
# what P2's training-run name means
PPO_EXTRA = {"P2": "in that training run, half of the episodes started from states of the scripted demonstrations"}
# plainer sentences than the index's for two classes
PLAIN_PAGE = {"S-kept": "The task succeeded, and the success still held at the last step.",
              "S-undone": "The task succeeded, but the success did not last until the end."}
# the terms of the summary table, explained where they first appear
TERMS = [
    ("Original evaluation", "the evaluation of the same policy or generator, on the same seeds and settings, that this "
                            "page's run repeats; the two are compared episode by episode."),
    ("PPO", "a policy trained by reinforcement learning in this simulation. It sees the simulator's state (true "
            "positions), not images. Deterministic: it always takes its most likely action. A checkpoint is the policy as "
            "saved at one point of its training."),
    ("Diffusion Policy", "a policy that learned to copy 500 scripted demonstrations; it outputs the joint targets that "
                         "the generator commanded. State input: it sees the simulator's state. Image input: it sees the "
                         "task's two cameras and the robot's own state. Seeds 1 and 2 are two trainings that differ only "
                         "in their random start."),
    ("Analytical generator", "the script that made the demonstrations, by inverse kinematics and motion planning from "
                             "the simulator's true positions."),
    ("Tool and pad gap", "the tool is the point between the two finger pads; the pad gap is the distance between them."),
]


def plural(n: int, one: str, many: str | None = None) -> str:
    return f"{n:,} {one if n == 1 else (many or one + 's')}"


def tidy(line: str) -> str:
    """The index's rule-based line, with "-0.0 cm" and "1 steps" written properly."""
    return re.sub(r"(?<![\d.])1 steps\b", "1 step", re.sub(r"(?<![\d.])-0\.0(?=\s)", "0.0", line))


def esc(x) -> str:
    return html.escape(str(x), quote=True)


def run_title(run: str) -> str:
    return f"{run} · {NAME.get(run, RUNS[run]['behaviour'])}"


def run_what(run: str) -> str:
    R = RUNS[run]
    w = WHAT[R["kind"]]
    if R["kind"] == "dp":
        inp = "the two camera images and the robot's own state (joints, tool pose, pad gap)" if R.get("rgb") else \
            "the simulator's state (robot, object and bowl)" if R["task"] == "bowl" else \
            "the simulator's state (robot, drawer opening and handle position)"
        seed = R["exp"].rsplit("_s", 1)[-1]
        return f"{w}. Input: {inp}. Training seed {seed}"
    if R["kind"] == "ppo":
        extra = f"; {PPO_EXTRA[run]}" if run in PPO_EXTRA else ""
        return f"{w} (training {R['behaviour'].removeprefix('PPO, ')}{extra})"
    return w


def fmt(x: float) -> str:
    return f"{x:.4f}"


def comparison_line(s: dict) -> str:
    """This run against the original evaluation of the same policy or generator (datagen/gallery/summary.py)."""
    c = s["comparison"]
    if s["run"] == "X1":
        return (f"The original roll-out log has {c['original_success']:,} successes in {c['original_n']:,} roll-outs "
                f"and {c['original_kept']:,} kept at the bound {c['bound']:.3f} mm/step². Only the six episodes shown "
                f"were run again; {c['episodes_equal']} of {c['episodes']} equal their original rows (length, success, "
                f"filter verdict, smoothness).")
    if "kept" in c:
        mm = c.get("mismatch", [])
        txt = (f"Compared with the generator's original run: kept {c['kept']} of {s['n']} (original run: "
               f"{c['original_kept']}); generator labels "
               f"{fmt_gen(c['gen_classes'])} (original run: {fmt_gen(c['original_gen_classes'])}). "
               f"{c['episodes_equal']} of {c['episodes']} episodes equal the original run.")
        if mm:
            txt += (" Different from the original run: " + "; ".join(
                f"seed {m['seed']} ({lab(m['original'])} then, {lab(m['now'])} now)" for m in mm) + ".")
            if all(m.get("rrt_fallback") for m in mm):
                txt += (" These episodes used the planner's random fallback (RRTConnect) in the original run, which the "
                        "planning library, mplib 0.1.1, does not seed.")
        return txt
    dif_once, dif_end = c["diff_once"], c["diff_end"]
    same = abs(dif_once) < 1e-12 and abs(dif_end) < 1e-12 and c["episodes_equal"] == c["episodes"]
    head = "Same values as the original evaluation" if same else "Values differ from the original evaluation"
    return (f"{head}: success_once {fmt(s['success_once'])} (original {fmt(c['original_success_once'])}, difference "
            f"{dif_once:+.4f}); at the end {fmt(s['success_at_end'])} (original {fmt(c['original_success_at_end'])}, "
            f"difference {dif_end:+.4f}); {c['episodes_equal']} of {c['episodes']} episodes equal their original "
            f"episodes.")


def fmt_gen(d: dict) -> str:
    return ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in sorted(d.items())) or "none"


def lab(r: dict) -> str:
    return "kept" if r.get("kept") else (str(r.get("cls") or "failed").replace("_", " "))


# ------------------------------------------------------------------ lite selection
def lite_order(index: dict) -> list[tuple[str, int, str]]:
    """(run, seed, fill group) of every selected clip in the fill order of the module docstring, each clip once."""
    runs = {r["run"]: r for r in index["runs"] if not r.get("missing")}
    order, seen = [], set()

    def add(run, seed, group):
        if (run, seed) not in seen:
            seen.add((run, seed))
            order.append((run, seed, group))

    def cls_groups(run):
        return [g for g in runs[run]["groups"] if g["group"] == "class"] if run in runs else []

    for run in ORDER:  # (1)
        for g in cls_groups(run):
            add(run, g["seeds"][0], "1")
    for run in BOWL_POLICIES:  # (2)
        for g in cls_groups(run):
            if g["failure"] and len(g["seeds"]) > 1:
                add(run, g["seeds"][1], "2")
    if "P2" in runs:  # (3)
        for s in runs["P2"]["groups"][0]["seeds"]:
            add("P2", s, "3")
    for g in cls_groups("P2"):  # (4)
        if g["failure"] and len(g["seeds"]) > 2:
            add("P2", g["seeds"][2], "4")
    for run in DRAWER_RUNS:  # (5)
        for g in cls_groups(run):
            if g["failure"] and len(g["seeds"]) > 1:
                add(run, g["seeds"][1], "5")
    for run in ORDER:  # (6)
        if run in runs:
            for g in runs[run]["groups"]:
                for s in g["seeds"]:
                    add(run, s, "6")
    return order


def ffmpeg() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def transcode(src: pathlib.Path, dst: pathlib.Path, crf: int, scale: float) -> None:
    vf = [] if scale == 1.0 else ["-vf", f"scale=trunc(iw*{scale}/2)*2:trunc(ih*{scale}/2)*2:flags=area"]
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-i", str(src), *vf, "-c:v", "libx264", "-preset", "slow", "-crf",
                    str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst)], check=True)


def b64len(n: int) -> int:
    return 4 * ((n + 2) // 3)


def link_or_copy(src: pathlib.Path, dst: pathlib.Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


# ------------------------------------------------------------------ page
CSS = """
/* A case book: every class of outcome, with its rule, its count and its cases side by side. The clips in grids under
   each class; the class bars as the one graphic per run. Colour and type: white, black, grey panels, one accent
   (brick) for cautions and failures; system sans (no font is fetched: the page makes no request). Layout: one column
   up to 1240px; clips two across, one on a phone. */
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#1a1a19);--panel:light-dark(#f2f1ee,#242422);
--ink:light-dark(#111110,#ecebe8);--muted:light-dark(#55554f,#a8a7a1);--line:light-dark(#d8d8d4,#3a3a37);
--ok:light-dark(#111110,#ecebe8);--bad:light-dark(#b8321b,#e0785c);--track:light-dark(#e6e5e1,#30302d)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}html{scroll-padding-top:56px}
body{margin:0;background:var(--bg);color:var(--ink);overflow-x:clip;
font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif}
main{max-width:1240px;margin:0 auto;padding:24px max(4vw,14px) 64px}
h1{font-size:clamp(28px,4vw,40px);line-height:1.08;margin:4px 0 8px;text-wrap:balance}
h2{font-size:24px;margin:44px 0 8px;padding-top:10px;border-top:3px solid var(--ink)}
h3{font-size:19px;margin:34px 0 4px}h4{font-size:16px;margin:20px 0 8px}
.panel{background:var(--panel);border-radius:4px;padding:14px 18px;margin:14px 0}
.muted,.note,small{color:var(--muted)}.note{font-size:14px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px}
th,td{border-bottom:1px solid var(--line);padding:6px 7px;text-align:left;vertical-align:top}
th{font-weight:600;white-space:nowrap}td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.bars{display:grid;grid-template-columns:max-content minmax(0,1fr) max-content;gap:4px 12px;align-items:center;
font-size:14px;margin:10px 0 14px;max-width:900px}.track{background:var(--track);border-radius:2px;height:12px}
.bar{height:12px;border-radius:2px;min-width:2px}.bar.ok{background:var(--ok)}.bar.bad{background:var(--bad)}
.bars .num{font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}
.cls{margin:8px 0 1px}.cls b{font-weight:700}.rule{font-size:14px;color:var(--muted);margin:0 0 6px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(520px,100%),1fr));gap:16px}
figure{margin:0;background:var(--panel);border-radius:4px;padding:8px}
video{width:100%;height:auto;display:block;background:#000;border-radius:2px}
figcaption{font-size:14px;margin-top:6px}.tag{display:inline-block;border:1px solid var(--line);border-radius:3px;
padding:0 5px;margin:2px 4px 0 0;font-size:12px}.ref{font-size:14px;color:var(--muted);border:1px dashed var(--line)}
.terms{margin:4px 0 12px;padding-left:20px;max-width:980px}.terms li{margin:2px 0}
.howto{margin:6px 0 0;padding-left:22px}.howto li{margin:3px 0}.warn{color:var(--ink)}
.warn::marker{color:var(--bad)}nav{display:flex;flex-wrap:wrap;gap:6px 16px;padding:8px 0;font-size:15px}
nav a{color:var(--ink)}@media(min-width:900px){nav{position:sticky;top:0;background:var(--bg);z-index:2}}
"""


def how_to_read() -> str:
    lines = [
        "Each clip is one whole episode (one attempt at the task), one frame per control step at 15 frames per second "
        "(real time), not cut at success.",
        "Left: a third-person camera added for this page only; no policy sees it. Right: the task's two cameras, "
        "exterior above wrist. Only I1 and I2 take them as input; their clips show them at the 160 × 90 the policy "
        "received, enlarged without smoothing.",
        "Timeline below the views: one row per success condition and per stage (such as object held), filled where "
        "true; a row for the gripper command; white line = current step; yellow line = first success.",
        "Success = all conditions true for 5 consecutive steps. success_once: success at some step; at the end: at the "
        "last step. S-undone: succeeded, then undone.",
        "Each episode has one class, from a fixed rule on logged values (printed with each class), never by eye.",
        "Examples: per run and class the 3 lowest seeds (the seed fixes an episode's start), plus each run's first 4 "
        "seeds. No episode was picked by hand.",
        "Tags under a clip: late = the episode reached its furthest stage only in its last 20 steps, so it may be slow "
        "rather than stuck. Generator runs also show the generator's own verdict and whether its keep rule keeps the "
        "episode.",
        "Caution 1: these runs have no contact-force limit; a contact can throw the bowl or the object out of the work "
        "area.",
        "Caution 2: the robot's base stands on a 0.20 × 0.20 × 0.15 m box on the table (the pedestal cell).",
    ]
    return "<ol class='howto'>" + "".join(f"<li{' class=warn' if l.startswith('Caution') else ''}>{esc(l)}</li>"
                                          for l in lines) + "</ol>"


def summary_table(summ: dict) -> str:
    rows = []
    for run in ORDER:
        s = next(x for x in summ["runs"] if x["run"] == run)
        if s["status"] == "MISSING":
            rows.append(f"<tr><td>{run}</td><td colspan=7>MISSING: its checkpoint or log was not found</td></tr>")
            continue
        c = s["comparison"]
        if run == "X1":
            once = f"{c['original_success']:,} / {c['original_n']:,} roll-outs succeeded (original log)"
            end = f"kept {c['original_kept']:,} (original log)"
        elif "kept" in c:
            once = f"{fmt(s['success_once'])} <small>(kept {c['kept']}; original run {c['original_kept']})</small>"
            end = f"{fmt(s['success_at_end'])} <small>(original {fmt(c['original_success_at_end'])})</small>"
        else:
            once = f"{fmt(s['success_once'])} <small>(original {fmt(c['original_success_once'])})</small>"
            end = f"{fmt(s['success_at_end'])} <small>(original {fmt(c['original_success_at_end'])})</small>"
        cc = " · ".join(f"{esc(k)} {v}" for k, v in s["class_counts"].items() if v)
        n = "6 re-run" if run == "X1" else f"{s['n']:,}"
        match = {"MATCH": "yes", "NO MATCH": "no"}.get(s["status"], s["status"])
        rows.append(f"<tr><td><a href='#{run}'>{run}</a></td><td>{'bowl' if s['task'] == 'bowl' else 'drawer'}</td>"
                    f"<td>{esc(RUNS[run]['behaviour'])}</td><td class=num>{n}</td><td>{once}</td><td>{end}</td><td>{cc}</td>"
                    f"<td>{esc(match)}</td></tr>")
    return ("<table><thead><tr><th>run</th><th>task</th><th>policy or generator</th><th>episodes</th><th>success_once</th>"
            "<th>success at the end</th><th>episodes per class</th><th>matches the original evaluation</th></tr></thead>"
            "<tbody>" + "".join(rows) + "</tbody></table>")


def bars(s: dict) -> str:
    n = sum(s["class_counts"].values())
    out = []
    for c, v in s["class_counts"].items():
        if not v:
            continue
        w = 100.0 * v / n
        kind = "ok" if c in SUCCESS_CLASSES else "bad"
        out.append(f"<span><b>{esc(c)}</b> <small>{'success' if kind == 'ok' else 'failure'}</small></span>"
                   f"<div class=track><div class='bar {kind}' style='width:{w:.2f}%'></div></div>"
                   f"<span class=num>{v:,} ({w:.1f}%)</span>")
    return "<div class=bars>" + "".join(out) + "</div>"


def clip_card(run: str, ep: dict, src: str | None, ref: str | None, flags: dict | None) -> str:
    tags = "".join(f"<span class=tag>{esc(t)}</span>" for t in ep["tags"])
    first = f"first success at step {ep['first_success']}" if ep["first_success"] else "no success"
    head = f"<b>seed {ep['seed']}</b> · {esc(ep['class'])} · length {plural(ep['length'], 'step')} · {first}"
    g = ""
    if flags and flags.get("n_mismatches"):
        n = flags["n_mismatches"]
        where = "; ".join(f"{m['flag']} at step {m['t']}" for m in flags["mismatches"][:3])
        g = (f"<div class=note>Check: {plural(n, 'flag value')} recomputed from the restored state "
             f"{'differs' if n == 1 else 'differ'} from the log ({esc(where)}). In this clip, the pad gap and the tool "
             f"position differ from the run's by at most "
             f"{1e6 * max(flags['max_abs_gap_diff_m'], flags['max_abs_tcp_diff_m']):.0f} µm.</div>")
    if src is None:
        body = f"<div class=ref>{esc(ref)}</div>"
    else:
        body = f"<video controls muted loop playsinline preload=metadata src='{src}'></video>"
    return (f"<figure id='{run}-{ep['seed']}'>{body}<figcaption>{head}<br>{tags}<div>{esc(tidy(ep['what']))}</div>{g}"
            f"</figcaption></figure>")


def section(run: str, r: dict, s: dict, srcs: dict, flags: dict, lite: bool) -> str:
    eps = {e["seed"]: e for e in r["episodes"]}
    out = [f"<h3 id='{run}'>{esc(run_title(run))}</h3>",
           f"<p>{esc(run_what(run)[0].upper() + run_what(run)[1:])}. {plural(s['n'], 'episode')} classified.</p>",
           f"<p class=note>{esc(comparison_line(s))}</p>", bars(s)]
    md5 = [v for k, v in flags.items() if k[0] == run and v.get("md5_checked")]
    cmp = received_vs_rerendered().get(run) if md5 else None
    if cmp:
        out.append(f"<p class=note>The policy views in these clips are re-rendered from the saved states at the policy's "
                   f"input size. They were compared with the images the policy received, saved by a second run of the "
                   f"same evaluation (its images have the checksums logged in the first run): "
                   f"{cmp['rerendered_identical']:,} of {cmp['frames']:,} frames are identical. In the others, up to "
                   f"{cmp['max_pixels_differing']:,} of {cmp['pixels_per_frame']:,} pixels differ, "
                   f"{100 * cmp['share_of_differing_by_1_level']:.1f}% of them by 1 of 255 brightness levels; no frame has "
                   f"more than {plural(cmp['max_pixels_over_1_level'], 'pixel')} that differ by more.</p>")
    elif md5:
        n = sum(int(v["L"]) + 1 for v in md5)
        bad = sum(len(v["md5_mismatch_steps"]) for v in md5)
        out.append(f"<p class=note>The policy views in these clips are re-rendered from the saved states at the policy's "
                   f"input size. In the {len(md5)} rendered episodes, {n - bad:,} of {n:,} frames are bit-identical to "
                   f"the images the policy received (compared by checksum). The received images were not stored, so the "
                   f"others are not compared pixel by pixel. A state restored into a rebuilt scene gives the link poses "
                   f"to about 0.1 µm; datagen/gallery/restore_render_check.py measures how many pixels of a policy image "
                   f"such a difference changes.</p>")
    for g in r["groups"]:
        if g["group"] == "class":
            out.append(f"<div class=cls><b>{esc(g['class'])}</b> ({g['count']:,}): {esc(PLAIN_PAGE.get(g['class'], g['plain']))}</div>"
                       f"<div class=rule>Rule: {esc(g['rule'])}.</div>")
    shown: dict[int, str] = {}
    for g in r["groups"]:
        title = "First 4 episodes in seed order (whatever their class)" if g["group"] != "class" else \
            f"{g['class']}: " + ("the only episode" if g["count"] == 1 else
                                 ("both episodes" if g["count"] == 2 else f"all {g['count']} episodes")
                                 if g["count"] == len(g["seeds"]) else f"the {len(g['seeds'])} lowest seeds of "
                                 f"{g['count']:,} episodes")
        cards, missing = [], 0
        for sd in g["seeds"]:
            key = (run, sd)
            if key not in srcs:
                missing += 1
                continue
            if sd in shown:
                cards.append(f"<figure class=ref>seed {sd} ({esc(eps[sd]['class'])}): the same clip as above, under "
                             f"{esc(shown[sd])}. <a href='#{run}-{sd}'>Go to it</a>.</figure>")
                continue
            cards.append(clip_card(run, eps[sd], srcs[key], None, flags.get(key)))
            shown[sd] = title.split(":")[0]
        note = (f"<p class=note>{plural(missing, 'more clip')} of this group {'is' if missing == 1 else 'are'} on the full "
                f"page.</p>") if missing and lite else ""
        out.append(f"<h4>{esc(title)}</h4>" + (f"<div class=grid>{''.join(cards)}</div>" if cards else "") + note)
    return "".join(out)


def build_page(index: dict, summ: dict, srcs: dict, flags: dict, lite: bool, note: str) -> str:
    runs = {r["run"]: r for r in index["runs"] if not r.get("missing")}
    sm = {s["run"]: s for s in summ["runs"]}
    parts = [f"<!DOCTYPE html><html lang=en><head><meta charset=utf-8><title>{esc(TITLE)}</title>",
             "<meta name=description content='A case gallery of simulation clips that shows how each robot policy and "
             "data generator succeeds and fails at two tasks: putting an object in a bowl and closing a drawer. The "
             "clips are grouped by outcome class, with counts, the rule behind each class and a timeline of the "
             "success conditions.'>",
             "<meta name=viewport content='width=device-width,initial-scale=1'>",
             f"<style>{CSS}</style></head><body><main>",
             f"<h1>{esc(TITLE)}</h1><p class=muted>{esc(note)}</p>",
             "<nav><a href='#howto'>How to read</a><a href='#summary'>Summary</a><a href='#bowl'>Bowl task</a>"
             "<a href='#drawer'>Drawer task</a><a href='#X1'>X1</a></nav>",
             f"<div class=panel id=howto><h2 style='border:0;margin-top:0'>How to read this page</h2>{how_to_read()}</div>",
             "<h2 id=summary>Summary</h2><p class=note>One row per run. A run is one policy or generator on one task. The "
             "numbers are this page's run of each evaluation; the values of the original evaluation are in brackets. A "
             "run matches the original evaluation when its success_once is within 0.02 of it (generator runs: the kept "
             "count within 2% of the episodes; X1: all six episodes equal). The classes are explained in each section. "
             "Terms used in the table:</p><ul class='note terms'>"
             + "".join(f"<li><b>{esc(k)}:</b> {esc(v)}</li>" for k, v in TERMS)
             + f"</ul><div class=scroll>{summary_table(summ)}</div>"]
    parts.append("<h2 id=bowl>Bowl task: put the object in the bowl</h2><p class=note>Success: the object rests in the "
                 "bowl, the gripper is open and clear of it, and the robot is still, all for 5 consecutive steps. "
                 "Episodes last 200 steps (13.3 s) unless a generator ends them earlier.</p>")
    for run in BOWL_RUNS:
        parts.append(section(run, runs[run], sm[run], srcs, flags, lite) if run in runs else
                     f"<h3 id='{run}'>{run}: MISSING</h3>")
    parts.append("<h2 id=drawer>Drawer task: close the drawer</h2><p class=note>Success: the drawer is within 1 cm of "
                 "closed and the robot is still, for 5 consecutive steps. Episodes last 120 steps (8 s) unless a "
                 "generator ends them earlier. The push point is where the closed finger tips touch the drawer's "
                 "handle.</p>")
    for run in DRAWER_RUNS:
        parts.append(section(run, runs[run], sm[run], srcs, flags, lite) if run in runs else
                     f"<h3 id='{run}'>{run}: MISSING</h3>")
    parts.append("<h2>X1: the roll-outs that built the drawer dataset</h2><p class=note>A roll-out is one episode run to "
                 "collect data; it ends at its first success. A successful roll-out was kept, or rejected by a filter; "
                 "here the smoothness filter. It takes the second difference of the commanded tool position (how much "
                 "the commanded motion changes from one step to the following one; higher means jerkier), and compares "
                 "its 95th percentile with a bound set from the scripted demonstrations.</p>")
    parts.append(section("X1", runs["X1"], sm["X1"], srcs, flags, lite) if "X1" in runs else "<h3 id=X1>X1: MISSING</h3>")
    parts.append("</main></body></html>")
    return "\n".join(parts)


def received_vs_rerendered() -> dict:
    """Per I run, datagen/gallery/received_vs_rerendered.py's summary, only if its second run received exactly the images
    of the gallery's run (so that the comparison is with what the policy saw)."""
    p = logs() / "gallery" / "received_vs_rerendered.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text())
    return {r: v["summary"] for r, v in d.items()
            if v["summary"]["frames"] == v["summary"]["dump_md5_is_logged_md5"] == v["summary"]["rerun_md5_is_gallery_md5"]}


def render_logs() -> dict:
    """The flag check of every rendered episode ($DG/gallery/render/<run>_<seed>.json, datagen/gallery/render.py)."""
    out = {}
    for p in (dg() / "gallery" / "render").glob("*.json"):
        r = json.loads(p.read_text())
        out[(r["run"], int(r["seed"]))] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=None, help="default: $DG/gallery/gallery_index.json (datagen/gallery/select.py)")
    ap.add_argument("--name", default=PAGE_NAME, help="the pages' folder under $DG/gallery/")
    a = ap.parse_args()
    index = json.loads((pathlib.Path(a.index) if a.index else default_index()).read_text())
    summ = json.loads((dg() / "gallery" / "summary.json").read_text())
    flags = render_logs()
    clips = dg() / "gallery" / "clips"
    out = dg() / "gallery" / a.name
    (out / "clips").mkdir(parents=True, exist_ok=True)
    # ---- full page
    srcs = {}
    for r in index["runs"]:
        for e in r.get("episodes", []):
            f = f"{r['run']}_{e['seed']}.mp4"
            link_or_copy(clips / f, out / "clips" / f)
            srcs[(r["run"], e["seed"])] = f"clips/{f}"
    full_note = ("Full version: every selected clip, as files in the clips folder beside this page. The lite version "
                 "holds a subset in one file.")
    (out / "index.html").write_text(build_page(index, summ, srcs, flags, False, full_note))
    # ---- lite page
    order = lite_order(index)
    n1 = sum(1 for x in order if x[2] == "1")
    lite_dir = out / "lite_clips"
    lite_dir.mkdir(exist_ok=True)
    base = len(build_page(index, summ, {}, flags, True, "x" * 400).encode())
    per_clip = 1200  # caption and markup per clip, generous

    settings = [(None, 1.0)] + [(c, 1.0) for c in (26, 29, 32, 35)] + [(35, s) for s in (0.85, 0.7, 0.6)]
    chosen = None
    for crf, scale in settings:
        # fill group (1) alone must fit
        sz1 = []
        for run, seed, group in order[:n1]:
            src = clips / f"{run}_{seed}.mp4"
            if crf is None:
                sz1.append(src.stat().st_size)
            else:
                dst = lite_dir / f"{run}_{seed}_crf{crf}_s{scale}.mp4"
                if not dst.exists():
                    transcode(src, dst, crf, scale)
                sz1.append(dst.stat().st_size)
        if base + sum(b64len(x) + per_clip for x in sz1) <= LITE_MAX_BYTES and n1 <= LITE_MAX_CLIPS:
            chosen = (crf, scale)
            break
    if chosen is None:
        raise SystemExit("fill group (1) of the lite page does not fit even at the lowest setting")
    crf, scale = chosen
    total, picked = base, []
    for run, seed, group in order:
        src = clips / f"{run}_{seed}.mp4" if crf is None else lite_dir / f"{run}_{seed}_crf{crf}_s{scale}.mp4"
        if crf is not None and not src.exists():
            transcode(clips / f"{run}_{seed}.mp4", src, crf, scale)
        add = b64len(src.stat().st_size) + per_clip
        if total + add > LITE_MAX_BYTES or len(picked) + 1 > LITE_MAX_CLIPS:
            break
        total += add
        picked.append((run, seed, group, src))
    lsrcs = {(run, seed): "data:video/mp4;base64," + base64.b64encode(src.read_bytes()).decode()
             for run, seed, group, src in picked}
    lite_note = (f"Lite version: one self-contained file with {len(picked)} of the {len(order)} selected clips, chosen in "
                 f"a fixed order (one per run and class first). The full version has them all.")
    page = build_page(index, summ, lsrcs, flags, True, lite_note)
    while len(page.encode()) > LITE_MAX_BYTES and picked:  # the estimate was too low: drop from the end of the order
        run, seed, _, _ = picked.pop()
        lsrcs.pop((run, seed))
        page = build_page(index, summ, lsrcs, flags, True, lite_note.replace(f"with {len(picked) + 1} of",
                                                                           f"with {len(picked)} of"))
    (out / "gallery_lite.html").write_text(page)
    info = {"full": str((out / "index.html").relative_to(dg().parent)), "full_clips": len(srcs),
            "lite": str((out / "gallery_lite.html").relative_to(dg().parent)), "lite_bytes": len(page.encode()),
            "lite_clips": len(picked), "selected_clips": len(order), "group1_clips": n1,
            "lite_encoding": "the full clips unchanged" if crf is None else f"re-encoded at CRF {crf}, scale {scale}",
            "lite_fill_groups": {k: sum(1 for p in picked if p[2] == k) for k in "123456"},
            "first_not_included": next(((r, s, gr) for r, s, gr in order if (r, s) not in lsrcs), None)}
    (out / "lite_build.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
