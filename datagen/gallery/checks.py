#!/usr/bin/env python3
"""Checks of the case gallery's selection, clips and pages, in one file (the class counts are checked by
datagen/gallery/summary.py, the classes by datagen/tests/test_gallery_classify.py).

selection        the index equals the selection rule applied to the logs again (datagen/gallery/select.py, build()).
flags            every rendered episode's log ($DG/gallery/render/<run>_<seed>.json, datagen/gallery/render.py): at
                 every step the flags recomputed by the task's own evaluate() on the restored state equal the logged flags,
                 success recomputed as 5 consecutive steps equals the logged success, and the scene (object, drawer
                 size) is the logged one. Listed beside it, not part of the check: for I1 and I2, how many re-rendered
                 policy images have the md5 of the image the policy received (datagen/gallery/restore_render_check.py
                 measures why some do not).
page             the lite page: at most LITE_MAX_BYTES and LITE_MAX_CLIPS clips; every run and every class that has
                 episodes has a clip; nothing on the page refers to another host or file (no src/href other than data:
                 and #anchors, no url(), no @import, no http(s)://); every clip of both pages is H.264, yuv420p, 15
                 frames per second, has one frame per logged state of its episode, and decodes to the end without an
                 error (the ffmpeg of imageio-ffmpeg reads the stream header, decodes and counts the frames). The pages
                 are not opened in a browser.
machine_details  a text search of the lite page, and of the bytes of every clip embedded in it, finds none of the
                 identity strings of the machine that runs the check (sensitive_terms(): host name, user name, home
                 folder, PROJECT_ROOT, DATA_ROOT, the GPU's name, fixed path prefixes). Listed beside it: the same
                 search of the full page and its clip files, and how often "GPU" and the short words of the GPU's name occur in
                 the lite file inside the base64 video data (by chance) and outside it.
Writes $DG/gallery/<name>/checks.json and prints a summary.
Usage: $DG_PY datagen/gallery/checks.py [--index $DG/gallery/gallery_index.json] [--name case_page]
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import pathlib
import re
import socket
import subprocess
import tempfile

from datagen.gallery.page import LITE_MAX_BYTES, LITE_MAX_CLIPS, PAGE_NAME
from datagen.gallery.runs import dg
from datagen.gallery.select import build, default_index


def probe(path: pathlib.Path, frames_expected: int | None) -> dict:
    """Codec, pixel format and frame rate from the stream header, then a full decode that counts the frames; both with
    the ffmpeg of imageio-ffmpeg."""
    import imageio_ffmpeg

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    try:
        gen = imageio_ffmpeg.read_frames(str(path))
        meta = next(gen)
        gen.close()
        head_err = ""
    except Exception as e:  # noqa: BLE001 - an unreadable clip fails the check
        meta, head_err = {}, repr(e)[:300]
    dec = subprocess.run([ff, "-nostdin", "-v", "error", "-progress", "pipe:1", "-i", str(path), "-f", "null", "-"],
                         capture_output=True, text=True)
    frames = max((int(x.split("=", 1)[1]) for x in dec.stdout.splitlines()
                  if x.startswith("frame=") and x.split("=", 1)[1].strip().isdigit()), default=-1)
    st = {"codec": meta.get("codec"), "pix_fmt": meta.get("pix_fmt"), "fps": meta.get("fps"),
          "size": list(meta["size"]) if meta.get("size") else None, "frames": frames}
    ok = (not head_err and st["codec"] == "h264" and str(st["pix_fmt"]).split("(")[0] == "yuv420p" and st["fps"] == 15.0
          and dec.returncode == 0 and not dec.stderr.strip()
          and (frames_expected is None or frames == frames_expected))
    return {"ok": ok, "stream": st, "header_err": head_err, "decode_err": dec.stderr.strip()[:300]}


def selection_check(index: dict) -> dict:
    """The index against the selection rule applied to the logs again."""
    again = build()
    diffs = [a["run"] for a, b in zip(index["runs"], again["runs"])
             if json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True)]
    same = json.dumps(index["runs"], sort_keys=True) == json.dumps(again["runs"], sort_keys=True)
    return {"equals_rule_applied_to_logs": same, "runs_differing": diffs, "pass": same}


def flag_check() -> dict:
    res = [json.loads(p.read_text()) for p in sorted((dg() / "gallery" / "render").glob("*.json"))]
    bad = [r for r in res if r["n_mismatches"] or not r["scene_ok"]]
    by_run: dict = {}
    for r in res:
        b = by_run.setdefault(r["run"], {"episodes": 0, "steps": 0, "flag_values": 0, "mismatched_values": 0,
                                         "episodes_with_mismatch": 0, "max_abs_gap_diff_m": 0.0,
                                         "max_abs_tcp_diff_m": 0.0, "md5_frames_checked": 0, "md5_mismatches": 0,
                                         "scene_ok": True, "class_changed_by_recomputed_flags": 0})
        b["episodes"] += 1
        b["steps"] += r["steps_compared"]
        b["flag_values"] += r["steps_compared"] * (len(r["flags_compared"]) + 1)
        b["mismatched_values"] += r["n_mismatches"]
        b["episodes_with_mismatch"] += bool(r["n_mismatches"])
        b["max_abs_gap_diff_m"] = max(b["max_abs_gap_diff_m"], r.get("max_abs_gap_diff_m", 0.0))
        b["max_abs_tcp_diff_m"] = max(b["max_abs_tcp_diff_m"], r.get("max_abs_tcp_diff_m", 0.0))
        if r["md5_checked"]:
            b["md5_frames_checked"] += r["L"] + 1
            b["md5_mismatches"] += len(r["md5_mismatch_steps"])
        b["scene_ok"] &= r["scene_ok"]
        b["class_changed_by_recomputed_flags"] += r["class_from_logged_flags"] != r["class_from_recomputed_flags"]
    details = [{"run": r["run"], "seed": r["seed"], "class": r["class_from_logged_flags"],
                "class_from_recomputed_flags": r["class_from_recomputed_flags"], "mismatches": r["mismatches"]}
               for r in bad]
    return {"episodes": len(res), "pass": not bad, "by_run": by_run, "failures": details}


def gpu_names() -> list[str]:
    """The GPU names that nvidia-smi gives; none where it is missing."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return sorted({g.strip() for g in out.splitlines() if g.strip()})


def gpu_words() -> tuple[list[str], list[str]]:
    """From the GPU's name: the terms to search (each pair of consecutive words, and each word of at least 5 letters),
    and its short words (searched only as bare words: in base64 data they occur by chance)."""
    terms, short = set(), set()
    for g in gpu_names():
        w = g.split()
        terms.update(f"{a} {b}" for a, b in zip(w, w[1:]))
        terms.update(x for x in w if x.isalpha() and len(x) >= 5)
        short.update(x for x in w if len(x) < 5)
    return sorted(terms), sorted(short)


def sensitive_terms() -> list[str]:
    import pwd

    pw = pwd.getpwuid(os.getuid())  # the account's home folder from the password database, whatever $HOME says
    home = pathlib.Path(pw.pw_dir)
    terms = {socket.gethostname(), socket.getfqdn(), os.environ.get("USER", ""), pw.pw_name, pw.pw_dir,
             str(home.parent).rstrip("/") + "/", str(pathlib.Path.home()), os.environ.get("PROJECT_ROOT", ""),
             os.environ.get("DATA_ROOT", "")}
    try:
        terms.add(pathlib.Path("/etc/hostname").read_text().strip())
    except OSError:
        pass
    terms.update(gpu_names())
    terms.update(gpu_words()[0])
    terms.update(["/tmp/", "/mnt/", "/usr/", "/opt/", "/root", "file://", "~/", "GPU 0", "GPUs", "GPU count", "@gmail"])
    return sorted(t for t in terms if t and len(t) >= 3)


def page_checks(name: str, index: dict) -> dict:
    out = dg() / "gallery" / name
    page = (out / "gallery_lite.html").read_text()
    size = len(page.encode())
    uris = re.findall(r"src='data:video/mp4;base64,([A-Za-z0-9+/=]+)'", page)
    # anything that could make a request: src/href that is not data: or #, url(, @import, http(s)://, <link, <script src
    no_data = re.sub(r"data:video/mp4;base64,[A-Za-z0-9+/=]+", "DATA", page)
    refs = re.findall(r"(?:src|href)\s*=\s*['\"]?(?!DATA|#)([^'\" >]+)", no_data)
    ext = refs + re.findall(r"url\(|@import|https?://|<link\b|<script\b[^>]*\bsrc", no_data)
    # every run and every class with episodes has an embedded clip on the page (in its group, or the same clip shown
    # in the run's "first 4" group and referred to from the class group)
    missing = []
    for r in index["runs"]:
        if r.get("missing"):
            continue
        for g in r["groups"]:
            if g["group"] == "class" and not any(f"<figure id='{r['run']}-{s}'><video" in no_data for s in g["seeds"]):
                missing.append((r["run"], g["class"]))
    eps = {(r["run"], e["seed"]): e["length"] for r in index["runs"] for e in r.get("episodes", [])}
    ids = re.findall(r"<figure id='([A-Z0-9]+)-(\d+)'><video", no_data)
    probes_lite, sens_hits = [], {}
    terms = sensitive_terms()
    # the page's text without the base64 payloads (encoded video is not text; short terms match it by chance),
    # and below the decoded bytes of every embedded clip
    low = no_data.lower()
    for t in terms:
        if t.lower() in low:
            sens_hits[t] = low.count(t.lower())
    # and the whole file, payloads included, for the identity strings (long or with characters base64 does not use)
    import pwd

    for t in (socket.gethostname(), pwd.getpwuid(os.getuid()).pw_name, pwd.getpwuid(os.getuid()).pw_dir, *[
            x for x in terms if " " in x or "-" in x]):
        if t and len(t) >= 6 and t in page:
            sens_hits[f"{t} (raw file)"] = page.count(t)
    with tempfile.TemporaryDirectory(dir=str(dg() / "gallery")) as td:
        for (run, seed), b in zip(ids, uris):
            raw = base64.b64decode(b)
            for t in terms:
                if t.encode() in raw:
                    sens_hits[f"{t} (inside clip {run}_{seed})"] = 1
            p = pathlib.Path(td) / f"{run}_{seed}.mp4"
            p.write_bytes(raw)
            pr = probe(p, eps[(run, int(seed))] + 1)
            probes_lite.append({"clip": f"{run}_{seed}", **pr})
    probes_full = []
    for f in sorted((out / "clips").glob("*.mp4")):
        run, seed = f.stem.split("_")
        probes_full.append({"clip": f.stem, **probe(f, eps[(run, int(seed))] + 1)})
    full_page = (out / "index.html").read_text()
    full_refs = re.findall(r"(?:src|href)\s*=\s*['\"]?(?!#)([^'\" >]+)", full_page)
    full_bad = [x for x in full_refs if not x.startswith("clips/")]
    full_missing_files = [x for x in full_refs if x.startswith("clips/") and not (out / x).exists()]
    pg = {"lite_bytes": size, "lite_max_bytes": LITE_MAX_BYTES, "lite_clips": len(uris),
          "lite_max_clips": LITE_MAX_CLIPS, "within_limits": size <= LITE_MAX_BYTES and len(uris) <= LITE_MAX_CLIPS,
          "external_references": ext[:20], "runs_or_classes_without_clip": missing,
          "lite_clips_ok": sum(p["ok"] for p in probes_lite), "lite_clips_bad": [p for p in probes_lite if not p["ok"]],
          "full_clips_ok": sum(p["ok"] for p in probes_full), "full_clips": len(probes_full),
          "full_clips_bad": [p for p in probes_full if not p["ok"]], "full_page_other_refs": full_bad[:20],
          "full_page_missing_files": full_missing_files[:20], "browser": "not opened in a browser"}
    pg["pass"] = (pg["within_limits"] and not ext and not missing and not pg["lite_clips_bad"]
                  and not pg["full_clips_bad"] and not full_bad and not full_missing_files and len(uris) == len(ids))
    full_low = full_page.lower()
    full_hits = {t: full_low.count(t.lower()) for t in terms if t.lower() in full_low}
    for f in sorted((out / "clips").glob("*.mp4")):
        raw = f.read_bytes()
        full_hits.update({f"{t} (inside {f.name})": 1 for t in terms if t.encode() in raw})
    machine = {"terms_searched": len(terms), "hits": sens_hits, "pass": not sens_hits,
               "full_page_and_clips_hits": full_hits,
               "bare_words": {w: {"in_base64_video_data": page.count(w) - no_data.count(w),
                                  "outside_it": no_data.count(w)} for w in ["GPU", *gpu_words()[1]]}}
    return {"page": pg, "machine_details": machine}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=None, help="default: $DG/gallery/gallery_index.json (datagen/gallery/select.py)")
    ap.add_argument("--name", default=PAGE_NAME, help="the pages' folder under $DG/gallery/ (datagen/gallery/page.py)")
    a = ap.parse_args()
    index = json.loads((pathlib.Path(a.index) if a.index else default_index()).read_text())
    res = {"selection": selection_check(index), "flags": flag_check(), **page_checks(a.name, index)}
    p = dg() / "gallery" / a.name / "checks.json"
    p.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v["pass"] for k, v in res.items()}))
    print(json.dumps({"flags_by_run": res["flags"]["by_run"]}, indent=1))
    print(json.dumps({k: v for k, v in res["page"].items() if k not in ("lite_clips_bad", "full_clips_bad")}, indent=1))
    print(json.dumps(res["machine_details"], indent=1))


if __name__ == "__main__":
    main()
