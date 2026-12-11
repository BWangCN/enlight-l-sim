#!/usr/bin/env python3
"""Checks of openvla-7b on its training domain, the BridgeData V2 sample.

Inputs: the extracted sample ($DATA_ROOT/eval/openvla_bridge/episodes, bridge/scripts/bridge_v2_extract.py: openvla's
own labels), the responses ($DATA_ROOT/eval/openvla_bridge/responses, bridge/scripts/openvla_bridge_infer.py), the
checkpoint's config.json (bridge_orig statistics) and the junit XML of the parity tests. Writes
$DATA_ROOT/eval/openvla_bridge/openvla_bridge_eval.json with these sections:
  client_parity: bridge/tests/test_openvla_wrapper.py run in the openvla environment (--junit); pass if every test
      passed and none was skipped.
  oracle_round_trip, no model: the label of step t (built from observed states: state[t+1] - state[t] on the first
      six numbers, at the point the server returns, i.e. un-normalised) through this repository's conversion
      (openvla_7b.target_state, ee_pose) against the recorded REACHED state at t+1; pass if the position is within
      1e-4 m and the rotation within 1e-3 rad (angle between the two tool rotations) on every labelled step of every
      episode. Also computed (quantised_oracle): the labels quantised as the model must return them (BOUNDS_Q99
      normalisation, 256 uniform bins on [-1, 1], bin centres, un-normalisation: action_tokenizer.py and
      modeling_prismatic.py:506-536), the best a perfect model can do.
  corruptions: each variant against `none` on the same windows (primary metric, rotation error, gripper accuracy).
      Also per variant: how much it changes the responses against `none` on the same windows (fraction identical,
      tool-position change, fraction of gripper commands that flip between open and closed), which shows whether an
      input change reached the model; for the image variants the mean absolute input change (0-255 levels); the
      colour content of those frames (mean HSV saturation) and the fraction of the instructions that name a colour.
  primary_metric: one-step tool-position error |p[t] + a[0:3] - p[t+1]| (mm, WidowX base) against zero motion
      |p[t+1] - p[t]|; pass if the episode-bootstrap 95% interval of the difference is below 0.
Also computed: rotation error against zero motion, stratified by the step's ground-truth rotation (< 5 deg,
>= 5 deg); persistence (the previous step's displacement and Euler change repeated) at the model's only step;
direction cosine on moving windows (|dp| >= 5 mm); gripper accuracy; label facts (Euler wrap-arounds, gripper
binarisation); the rotation the WidowX controller executes for an oracle label (E(da) @ R[t] about the tool
point) against R[t+1]; and data evidence for the tool axes (approach direction before the gripper closes).
Top-level "pass": client_parity, oracle_round_trip and primary_metric pass, and the corruption responses exist.
Usage: source env.sh && $DATA_ROOT/envs/bridge/bin/python -m bridge.scripts.openvla_bridge_eval \
           --junit $DATA_ROOT/eval/openvla_bridge/parity_junit.xml
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import pathlib
import xml.etree.ElementTree as ET

import numpy as np

from bridge.policies import metrics
from bridge.policies import openvla_7b as V

DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])
EVAL_DIR = DATA_ROOT / "eval" / "openvla_bridge"
CKPT = DATA_ROOT / "checkpoints/openvla_7b/47a0ec7fc4ec123775a391911046cf33cf9ed83f"
OPENVLA_SRC = DATA_ROOT / "third_party/openvla"  # openvla@c8f03f4
TOL_M, TOL_RAD = 1e-4, 1e-3
CORRUPTIONS = ("bgr", "rot180", "wrong_prompt")
IMAGE_VARIANTS = {"bgr": lambda im: im[..., ::-1], "rot180": lambda im: im[:, ::-1, ::-1]}
COLOUR_WORDS = ("red", "green", "blue", "yellow", "orange", "purple", "pink", "white", "black", "brown", "gray", "grey",
                "silver")
CONTROLS = ("train_image",)
PRIMARY = "endpoint_mm"


def rot_angle(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    cos = (np.einsum("...ij,...ij->...", Ra, Rb) - 1.0) / 2.0
    return np.arccos(np.clip(cos, -1.0, 1.0))


def load_episodes() -> dict[int, dict]:
    index = json.loads((EVAL_DIR / "episodes" / "index.json").read_text())
    eps = {}
    for rec in index["episodes"]:
        d = np.load(EVAL_DIR / "episodes" / f"ep_{rec['k']:04d}.npz")
        eps[rec["k"]] = {"state": d["state"].astype(np.float64), "label": d["label"].astype(np.float64),
                         "label_t": d["label_t"], "action": d["action"].astype(np.float64),
                         "language": rec["language"], "T": rec["T"], "file_path": rec["file_path"]}
    return eps


def quantise(label: np.ndarray, stats: dict) -> np.ndarray:
    """Labels -> what the model can return: normalise (q01/q99, mask), digitise into 256 bins, decode, un-normalise."""
    q01, q99, mask = np.array(stats["q01"]), np.array(stats["q99"]), np.array(stats["mask"], dtype=bool)
    norm = np.where(mask, np.clip(2 * (label - q01) / (q99 - q01 + 1e-8) - 1, -1, 1), label)
    bins = np.linspace(-1, 1, 256)
    centers = (bins[:-1] + bins[1:]) / 2.0
    idx = np.clip(np.digitize(np.clip(norm, -1, 1), bins) - 1, 0, len(centers) - 1)
    dec = centers[idx]
    return np.where(mask, 0.5 * (dec + 1) * (q99 - q01) + q01, dec)


def roundtrip(eps: dict, actions_of) -> dict:
    """Max/percentile position and rotation errors of target_state(state[t], a) against state[t+1]."""
    pos, rot = [], []
    for e in eps.values():
        s, t = e["state"], e["label_t"]
        a = actions_of(e)
        tgt = V.target_state(s[t], a)
        pos.append(np.abs(tgt[:, :3] - s[t + 1, :3]).max(axis=1))
        rot.append(rot_angle(V.ee_pose(tgt)[:, :3, :3], V.ee_pose(s[t + 1])[:, :3, :3]))
    pos, rot = np.concatenate(pos), np.concatenate(rot)
    return {"n_steps": int(len(pos)), "pos_max_m": float(pos.max()), "pos_p99_m": float(np.percentile(pos, 99)),
            "rot_max_rad": float(rot.max()), "rot_p99_rad": float(np.percentile(rot, 99)),
            "frac_pos_within_tol": float(np.mean(pos <= TOL_M)), "frac_rot_within_tol": float(np.mean(rot <= TOL_RAD)),
            "pass": bool(pos.max() <= TOL_M and rot.max() <= TOL_RAD)}


def window_rows(eps: dict, resp: np.lib.npyio.NpzFile) -> list[dict]:
    rows = []
    for k, t, a in zip(resp["k"], resp["t"], resp["action"]):
        e = eps[int(k)]
        s, i = e["state"], int(t) - 1  # label index of step t
        assert e["label_t"][i] == t
        dp_true = s[t + 1, :3] - s[t, :3]
        R_t1 = V.ee_pose(s[t + 1])[:3, :3]
        preds = {"model": a, "zero": np.r_[np.zeros(6), e["label"][i, 6]],
                 "persistence": np.r_[s[t, :6] - s[t - 1, :6], e["label"][i, 6]]}
        row = {"episode": int(k), "t": int(t), "gt_rot_deg": float(np.degrees(rot_angle(V.ee_pose(s[t])[:3, :3], R_t1))),
               "gt_step_mm": float(1000 * np.linalg.norm(dp_true))}
        for name, p in preds.items():
            tgt = V.target_state(s[t], p)
            moving = np.linalg.norm(dp_true) >= 0.005
            dcos = float(np.dot(p[:3], dp_true) / (np.linalg.norm(p[:3]) * np.linalg.norm(dp_true) + 1e-12)) \
                if moving and np.linalg.norm(p[:3]) > 0 else float("nan")
            row[name] = {"endpoint_mm": float(1000 * np.linalg.norm(tgt[:3] - s[t + 1, :3])),
                         "rot_deg": float(np.degrees(rot_angle(V.ee_pose(tgt)[:3, :3], R_t1))),
                         "dir_cos": dcos,
                         "grip_acc": float((p[6] >= 0.5) == (e["label"][i, 6] >= 0.5))}
        rows.append(row)
    return rows


def response_change(ref: np.lib.npyio.NpzFile, var: np.lib.npyio.NpzFile) -> dict:
    """The variant's responses against `none` on the same windows: did the input change reach the model?"""
    idx = {(int(k), int(t)): i for i, (k, t) in enumerate(zip(ref["k"], ref["t"]))}
    j = [idx[(int(k), int(t))] for k, t in zip(var["k"], var["t"])]
    a, b = var["action"], ref["action"][j]
    dpos = 1000 * np.linalg.norm(a[:, :3] - b[:, :3], axis=1)
    return {"identical_frac": float(np.mean(np.all(a == b, axis=1))), "pos_change_mm_median": float(np.median(dpos)),
            "pos_change_mm_p90": float(np.percentile(dpos, 90)),
            "gripper_flip_frac": float(np.mean((a[:, 6] >= 0.5) != (b[:, 6] >= 0.5)))}


def input_facts(eps: dict, var: np.lib.npyio.NpzFile) -> dict:
    """On the stored frames a variant used (image_0, before the client's JPEG round trip and resize): mean |variant(img)
    - img| per image variant (0-255 levels, pooled over frames), the mean HSV saturation, and the fraction of the
    instructions that name a colour."""
    import re

    sums = {v: 0.0 for v in IMAGE_VARIANTS}
    sat, n = 0.0, 0
    for k in sorted({int(x) for x in var["k"]}):
        im = np.load(EVAL_DIR / "episodes" / f"ep_{k:04d}.npz")["image_0"][var["t"][var["k"] == k]].astype(np.int16)
        for v, f in IMAGE_VARIANTS.items():
            sums[v] += float(np.abs(f(im) - im).mean()) * len(im)
        mx, mn = im.max(-1), im.min(-1)
        sat += float(((mx - mn) / np.maximum(mx, 1)).mean()) * len(im)
        n += len(im)
    named = [bool(set(re.findall(r"[a-z]+", e["language"].lower())) & set(COLOUR_WORDS)) for e in eps.values()]
    return {"frames": n, "mean_abs_change_levels": {v: x / n for v, x in sums.items()}, "mean_hsv_saturation": sat / n,
            "instructions_naming_a_colour": float(np.mean(named)), "colour_words": list(COLOUR_WORDS)}


def corruption_sensitivity(eps: dict, ref_rows: list[dict]) -> dict:
    ref_by = {(r["episode"], r["t"]): r for r in ref_rows}
    ref_resp = np.load(EVAL_DIR / "responses" / "none.npz")
    out, not_degrading = {}, []
    for v in CORRUPTIONS + CONTROLS:
        f = EVAL_DIR / "responses" / f"{v}.npz"
        if not f.exists():
            out[v] = {"missing": True}
            not_degrading.append(v) if v in CORRUPTIONS else None
            continue
        rows = window_rows(eps, np.load(f))
        ref = [ref_by[(r["episode"], r["t"])] for r in rows]
        entry = {"n_windows": len(rows), "role": "control" if v in CONTROLS else "corruption"}
        for m in ("endpoint_mm", "rot_deg", "grip_acc"):
            epm_v, epm_r = metrics.episode_means(rows, "model", m), metrics.episode_means(ref, "model", m)
            b = metrics.bootstrap_diff(epm_v, epm_r)
            worse = b["ci95"][1] < 0 if metrics.HIGHER_BETTER.get(m, m == "grip_acc") else b["ci95"][0] > 0
            entry[m] = {"variant": float(np.mean(list(epm_v.values()))), "reference": float(np.mean(list(epm_r.values()))),
                        "diff": b["mean_diff"], "ci95": b["ci95"], "degrades_beyond_noise": bool(worse)}
        entry["response_change_vs_none"] = response_change(ref_resp, np.load(f))
        out[v] = entry
        if v in CORRUPTIONS and not entry[PRIMARY]["degrades_beyond_noise"]:
            not_degrading.append(v)
    res = {"metric": PRIMARY, "variants": out, "not_degrading": not_degrading}
    if (EVAL_DIR / "responses" / "bgr.npz").exists():
        res["input_facts"] = input_facts(eps, np.load(EVAL_DIR / "responses" / "bgr.npz"))
    return res


def primary_metric(rows: list[dict]) -> dict:
    out = {}
    for m in ("endpoint_mm", "rot_deg", "dir_cos", "grip_acc"):
        s = metrics.summarize(rows, [m], methods=("model", "zero", "persistence"))[m]
        out[m] = s
    b = out[PRIMARY]["vs_zero"]
    return {"metric": PRIMARY, "model": out[PRIMARY]["model"]["episode_mean"], "zero": out[PRIMARY]["zero"]["episode_mean"],
            "diff_ci95": b["ci95"], "n_episodes": b["n_episodes"], "pass": bool(b["ci95"][1] < 0), "all_metrics": out}


def rotation_strata(rows: list[dict]) -> dict:
    out = {}
    for name, sel in (("gt_rot_lt5", lambda r: r["gt_rot_deg"] < 5), ("gt_rot_ge5", lambda r: r["gt_rot_deg"] >= 5)):
        sub = [r for r in rows if sel(r)]
        if len({r["episode"] for r in sub}) < 5:
            out[name] = {"n_windows": len(sub), "too_few_episodes": True}
            continue
        b = metrics.bootstrap_diff(metrics.episode_means(sub, "model", "rot_deg"), metrics.episode_means(sub, "zero", "rot_deg"))
        out[name] = {"n_windows": len(sub), "model_deg": float(np.mean([r["model"]["rot_deg"] for r in sub])),
                     "zero_deg": float(np.mean([r["zero"]["rot_deg"] for r in sub])), "diff_ci95": b["ci95"],
                     "n_episodes": b["n_episodes"]}
    return out


def label_facts(eps: dict, stats: dict) -> dict:
    lab = np.concatenate([e["label"] for e in eps.values()])
    q01, q99 = np.array(stats["q01"])[:6], np.array(stats["q99"])[:6]
    outside = (lab[:, :6] < q01) | (lab[:, :6] > q99)
    raw_g = np.concatenate([e["action"][e["label_t"], 6] for e in eps.values()])
    wraps = np.abs(lab[:, 3:6]) > np.pi
    exe = []
    for e in eps.values():
        s, t = e["state"], e["label_t"]
        for i, ti in enumerate(t):
            T0, T1 = V.ee_pose(s[ti]), V.ee_pose(s[ti + 1])
            Te = V.executor_pose(T0, e["label"][i], s[ti, :3])
            exe.append(rot_angle(Te[:3, :3], T1[:3, :3]))
    exe = np.degrees(np.array(exe))
    return {"n_labels": int(len(lab)), "euler_wrap_fraction": float(wraps.any(axis=1).mean()),
            "outside_q01_q99_fraction": {"any_of_6": float(outside.any(axis=1).mean()),
                                         "per_dim": [float(x) for x in outside.mean(axis=0)]},
            "bin_width": [float(x) for x in (np.array(stats["q99"]) - np.array(stats["q01"]))[:6] / 255],
            "gripper_label_values": sorted({float(x) for x in np.unique(lab[:, 6])}),
            "raw_gripper_in_between_fraction": float(np.mean((raw_g > 0.05) & (raw_g < 0.95))),
            "executor_vs_label_rotation_deg": {"median": float(np.median(exe)), "p95": float(np.percentile(exe, 95)),
                                               "max": float(exe.max())}}


def frame_evidence(eps: dict) -> dict:
    """Approach direction before each first close command, in the tool frame of the closing step, for the code's
    convention (R = E(euler) @ D) and two alternatives (no D; intrinsic order Rx Ry Rz then D)."""
    def conv_code(e):
        return V.euler_to_matrix(e) @ V.DEFAULT_ROTATION

    def conv_noD(e):
        return V.euler_to_matrix(e)

    def conv_intrinsic(e):
        Rx = V.euler_to_matrix(np.array([e[0], 0, 0]))
        Ry = V.euler_to_matrix(np.array([0, e[1], 0]))
        Rz = V.euler_to_matrix(np.array([0, 0, e[2]]))
        return Rx @ Ry @ Rz @ V.DEFAULT_ROTATION

    res = {name: [] for name in ("code", "no_default_rotation", "intrinsic_xyz")}
    n_used = 0
    for e in eps.values():
        g = e["label"][:, 6]
        close = np.where((g[:-1] >= 0.5) & (g[1:] < 0.5))[0]
        if len(close) == 0:
            continue
        tc = int(e["label_t"][close[0] + 1])
        if tc < 4:
            continue
        s = e["state"]
        d = s[tc, :3] - s[tc - 3, :3]
        if np.linalg.norm(d) < 0.01:
            continue
        n_used += 1
        for name, f in (("code", conv_code), ("no_default_rotation", conv_noD), ("intrinsic_xyz", conv_intrinsic)):
            x_axis = f(s[tc, 3:6])[:, 0]
            res[name].append(float(np.degrees(np.arccos(np.clip(np.dot(d, x_axis) / np.linalg.norm(d), -1, 1)))))
    return {"n_grasps": n_used, "metric": "angle (deg) between the tool x axis at the closing step and the tool "
            "displacement over the 3 steps before it",
            **{k: {"median": float(np.median(v)), "p25": float(np.percentile(v, 25)), "p75": float(np.percentile(v, 75))}
               for k, v in res.items() if v}}


def client_parity(junit: pathlib.Path) -> dict:
    if not junit.exists():
        return {"pass": False, "missing": str(junit)}
    root = ET.parse(junit).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    tests, fails, errs, skips = (int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped"))
    names = [c.get("name") for c in suite.iter("testcase")]
    return {"junit": str(junit), "tests": tests, "failures": fails, "errors": errs, "skipped": skips,
            "cases": names, "pass": tests > 0 and fails == 0 and errs == 0 and skips == 0}


def mixture_check(norm_keys: list[str]) -> dict:
    """The checkpoint's norm_stats keys against openvla's two training mixtures (read with ast, not imported):
    prismatic/conf/vla.py notes that the first 70% of training used oxe_magic_soup_plus (with DROID), then
    oxe_magic_soup_plus_minus (without)."""
    tree = ast.parse((OPENVLA_SRC / "prismatic/vla/datasets/rlds/oxe/mixtures.py").read_text())
    node = next(n for n in tree.body if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "OXE_NAMED_MIXTURES")
    mix = ast.literal_eval(node.value)
    first, final = dict(mix["oxe_magic_soup_plus"]), dict(mix["oxe_magic_soup_plus_minus"])
    keys = set(norm_keys)
    return {"first_stage_mix": "oxe_magic_soup_plus", "final_mix": "oxe_magic_soup_plus_minus",
            "norm_stats_equal_final_mix": keys == set(final), "norm_stats_not_in_final_mix": sorted(keys - set(final)),
            "final_mix_not_in_norm_stats": sorted(set(final) - keys), "only_in_first_stage": sorted(set(first) - set(final)),
            "droid_weight_first_stage": first.get("droid")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--junit", default=str(EVAL_DIR / "parity_junit.xml"))
    ap.add_argument("--out", default=str(EVAL_DIR / "openvla_bridge_eval.json"))
    args = ap.parse_args()
    eps = load_episodes()
    lang = {k: e for k, e in eps.items() if e["language"]}
    stats = json.loads((CKPT / "config.json").read_text())["norm_stats"][V.UNNORM_KEY]["action"]
    norm_keys = sorted(json.loads((CKPT / "config.json").read_text())["norm_stats"])
    res = {"model": "openvla", "checkpoint": str(CKPT), "norm_stats_keys": norm_keys, "has_droid_key": "droid" in norm_keys,
           "training_mixtures": mixture_check(norm_keys),
           "episodes_total": len(eps), "episodes_with_language": len(lang),
           "client_parity": client_parity(pathlib.Path(args.junit)),
           "oracle_round_trip": {"tolerance": {"m": TOL_M, "rad": TOL_RAD}, "steps": "every labelled step of all episodes",
                                 "oracle": roundtrip(eps, lambda e: e["label"]),
                                 "quantised_oracle": roundtrip(eps, lambda e: quantise(e["label"], stats))},
           "label_facts": label_facts(eps, stats), "frame_evidence": frame_evidence(eps)}
    res["oracle_round_trip"]["pass"] = res["oracle_round_trip"]["oracle"]["pass"]
    none = EVAL_DIR / "responses" / "none.npz"
    if none.exists():
        rows = window_rows(lang, np.load(none))
        res["primary_metric"] = primary_metric(rows)
        res["corruptions"] = corruption_sensitivity(lang, rows)
        res["rotation_strata"] = rotation_strata(rows)
        res["n_windows"] = len(rows)
        timing = json.loads((EVAL_DIR / "responses" / "none.json").read_text())
        res["seconds_per_call_median"] = timing["seconds_per_call_median"]
    else:
        res["primary_metric"] = res["corruptions"] = {
            "missing": "no model responses (bridge/scripts/openvla_bridge_infer.py not run)"}
    res["pass"] = bool(res["client_parity"].get("pass") and res["oracle_round_trip"]["pass"]
                       and res["primary_metric"].get("pass") and "variants" in res["corruptions"])
    pathlib.Path(args.out).write_text(json.dumps(res, indent=1))
    show = {k: res[k] for k in ("client_parity", "oracle_round_trip", "label_facts", "frame_evidence")}
    show["client_parity"] = {k: v for k, v in res["client_parity"].items() if k != "cases"}
    print(json.dumps(show, indent=1))
    if "pass" in res["primary_metric"]:
        print(json.dumps({"response_change_vs_none": {v: e.get("response_change_vs_none")
                                                      for v, e in res["corruptions"]["variants"].items()},
                          "input_facts": res["corruptions"].get("input_facts")}, indent=1))
        print(json.dumps({"primary_metric": {k: v for k, v in res["primary_metric"].items() if k != "all_metrics"},
                          "not_degrading": res["corruptions"]["not_degrading"],
                          "rotation_strata": res["rotation_strata"], "pass": res["pass"]}, indent=1))


if __name__ == "__main__":
    main()
