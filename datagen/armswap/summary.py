"""The arm-swap tables, printed as markdown from the result files under $DATA_ROOT/eval/armswap/.

    python -m datagen.armswap.summary [--section all|main|models|oracle|open_loop|drawer|speeds|checks|cell]
                                      [--sync replan]

Sections:
  main       one row per policy and task: success in A / B / C, closest tool-to-target, E1, E3 (first and last let-go),
             E2 near the target, and the paired success differences B - C and A - B;
  models     the two models in A, B and C: every measure, the paired differences, the stage ladders and the counts;
  oracle     the oracle (both action forms) in A and in B with both syncs: the same tables, and its successes in B per
             sync over both tasks and forms;
  open_loop  open loop on the expert episodes: cosine, step-8 distance and gripper agreement per image source, the
             references, and the paired differences;
  drawer     drawer task: where the force-limit steps fall, from the logged steps of every drawer episode;
  speeds     the Enlight's measured joint speeds in B and C against its URDF velocity limits;
  checks     the checks of the cell, the DROID robot, the swap, the polaris wrapper and the runner, and the oracle in A:
             what passes, the measured values, and whether they passed;
  cell       the Enlight's base offset in the table_pad cell, the grasp centre of the simulated Robotiq, the reach maps.
Sources: results.json (datagen/armswap/analyze.py) and the runner's episode files under runs/
(datagen/armswap/batch.py), open_loop.json (datagen/armswap/open_loop.py), check_cell.json
(datagen/armswap/check_cell.py), expert_expert_<task>.json (datagen/armswap/expert.py --name expert_<task>),
check_droid_robot.json, check_grasp_hold_<form>.json, swap_views.json, polaris_checks.json
(bridge/scripts/polaris_checks.py), check_runner.json, table_pad_offset.json (bridge/scripts/table_pad_offset.py),
reach_maps.json (datagen/armswap/reach_maps.py), and datagen/armswap/robotiq.py (the pad centre against the gap).
A missing file gives empty cells ("–"). The speeds section needs bridge/assets/enlight_l_grav.urdf
(setup/fetch_and_generate.sh).
B and C are read in the sync given by --sync (runner.py; default replan, the sync of the model runs).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib

import numpy as np

DATA_ROOT = pathlib.Path(os.environ.get("DATA_ROOT", ""))
E = DATA_ROOT / "eval" / "armswap"
MODELS = ["pi05_droid", "pi05_droid_jointpos_polaris"]
ORACLES = ["oracle_velocity", "oracle_position"]
TASKS = ["bowl", "drawer"]
SYNCS = ["threshold", "replan"]
SYNC = "replan"  # the sync of B and C in the tables of the models (--sync)
LADDER = {"bowl": ["reached", "grasped", "lifted", "in_bowl", "released_at_rest", "success"],
          "drawer": ["touched", "moved", "closed", "success"]}


def J(name: str) -> dict:
    p = E / name
    return json.loads(p.read_text()) if p.exists() else {}


def f(x, nd: int = 1) -> str:
    if x is None:
        return "–"
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    return f"{x:.{nd}f}"


def ci(d: dict | None, scale: float = 1.0, nd: int = 2) -> str:
    if not d:
        return "–"
    return f"{scale * d['mean']:+.{nd}f} [{scale * d['ci'][0]:+.{nd}f}, {scale * d['ci'][1]:+.{nd}f}]"


def md(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def kn(c: dict | None) -> str:
    if not c:
        return "–"
    lo, hi = c["wilson"]
    return f"{c['success']}/{c['n']} ({100 * lo:.0f}–{100 * hi:.0f}%)"


def model_res(res: dict, model: str, task: str) -> dict:
    return res.get("models", {}).get(model, {}).get(task) or {}


# ------------------------------------------------------------------------------------------------ checks
def checks() -> str:
    cel, g2, g3, g4, g5, r = (J("check_cell.json"), J("check_droid_robot.json"), J("swap_views.json"),
                             J("polaris_checks.json"), J("check_runner.json"), J("results.json"))
    ex = {t: J(f"expert_expert_{t}.json").get("check", {}) for t in TASKS}
    gh = {fm: J(f"check_grasp_hold_{fm}.json") for fm in ("velocity", "position")}
    a_rows = cel.get("a", {}).get("rows", [])
    steady = max((x["steady_force_mean_n"] for x in a_rows), default=None)
    b = cel.get("b", {})
    rows = [["cell: press test (check_cell.py, part a)", "steady contact force ≤ 20 N and bowl ≤ 1 m/s, both robots",
             f"max steady mean {f(steady)} N; "
             + "; ".join(f"{x['robot']} {x['surface']}: first-impact peak {f(x['peak_force_n'])} N, steady "
                         f"{f(x['steady_force_mean_n'])} (max {f(x['steady_force_max_n'])}) N"
                         + (f", bowl top speed {f(x['bowl_speed_max_mps'], 3)} m/s" if x["surface"] == "rim" else "")
                         for x in a_rows), f(cel.get("a", {}).get("pass"))],
            ["cell: free-space tracking of the Enlight (check_cell.py, part b)",
             "settle time, α and time constant within 10% of the pedestal cell's", "; ".join(
                 f"{k} {f(b['pedestal_cell'][k], 3)} → {f(b['table_pad_with_limit'][k], 3)} "
                 f"({100 * b['relative_change'][k]:+.1f}%)"
                 for k in ("settle_s_median", "settle_s_max", "alpha_per_control_step_fit_median", "tau_fit_ms_median"))
             if b else "–", f(b.get("pass"))],
            ["cell: analytical generator with the limit on (expert.py)", "kept on ≥ 95 of 100 seeds per task",
             "; ".join(f"{t}: kept {ex[t].get('solved')}/{ex[t].get('n')}, success at the last step "
                       f"{ex[t].get('success_predicate')}/{ex[t].get('n')}" for t in TASKS),
             f(all(ex[t].get("pass_") for t in TASKS) if all(ex.values()) else None)],
            ["DROID robot: kinematics (check_droid_robot.py, part a)",
             "flange within 0.1 mm of the bridge's Franka kinematics (1000 joint vectors)",
             f"max flange error {f(g2.get('a', {}).get('flange_pos_err_mm_max'), 4)} mm, "
             f"{f(g2.get('a', {}).get('flange_rot_err_deg_max'), 3)} deg; grasp centre "
             f"{f(g2.get('a', {}).get('grasp_centre_pos_err_mm_max'), 4)} mm", f(g2.get("a", {}).get("pass"))],
            ["DROID robot: droid_100 replay (check_droid_robot.py, part b)",
             "median and p90 grasp-centre error at every horizon at most franka_response's", replay_line(g2),
             f(g2.get("b", {}).get("pass"))],
            ["DROID robot: grasp and hold (check_grasp_hold.py)", "the cube and three L1 objects, 20 of 20 each",
             "; ".join(f"{fm}: " + ", ".join(f"{o} {v['success']}/{v['n']}" for o, v in gh[fm].get("by_object", {}).items())
                       for fm in gh), f(all(x.get("pass") for x in gh.values()) if all(gh.values()) else None)],
            ["swap: drawn Franka (swap_views.py, part a)",
             "pad centre within 1 mm and 0.5 deg of the Grav's grasp centre; its inverse kinematics fails in < 1% of frames",
             "; ".join(f"{t}: max {f(g3[t]['a']['pad_pos_err_mm_max'], 4)} mm, {f(g3[t]['a']['pad_rot_err_deg_max'], 3)} "
                       f"deg, inverse-kinematics failures {g3[t]['a']['ik_failures']} of {g3[t]['frames']} frames"
                       for t in TASKS if t in g3), f(all(g3[t]["pass"]["a"] for t in TASKS if t in g3) if g3 else None)],
            ["swap: hidden Enlight (swap_views.py, part b)", "no Enlight, Grav or pad pixel in a swapped frame", "; ".join(
                f"{t}: frames with such pixels, exterior {g3[t]['b']['exterior']['frames_with_enlight_ids']}, wrist "
                f"{g3[t]['b']['wrist']['frames_with_enlight_ids']} (of {g3[t]['frames']})" for t in TASKS if t in g3),
             f(all(g3[t]["pass"]["b"] for t in TASKS if t in g3) if g3 else None)],
            ["swap: rest of the image (swap_views.py, part c)",
             "outside the robots and their shadows, ≥ 99% of pixels within 2 levels in every frame", "; ".join(
                 f"{t}: smallest fraction exterior {f(g3[t]['c']['exterior']['same_fraction_min'], 4)}, wrist "
                 f"{f(g3[t]['c']['wrist']['same_fraction_min'], 4)}" for t in TASKS if t in g3),
             f(all(g3[t]["pass"]["c"] for t in TASKS if t in g3) if g3 else None)],
            ["swap: still sheet (swap_views.py, part d)", "a sheet of 8 raw/swapped pairs per task",
             "swap_views_sheets/swap_<task>_seed40000000.png", f(all(g3[t]["pass"]["d"] for t in TASKS if t in g3) if g3 else None)],
            ["polaris wrapper (polaris_checks.py)",
             "client parity; oracle round trip within 1e-4 rad; the wrapper's row of the tip-space table", polaris_line(g4),
             f(all(g4["pass"].values()) if isinstance(g4.get("pass"), dict) else g4.get("pass"))],
            ["runner (check_runner.py)", "dry runs (zero motion, replay) in A, B and C without error; request bytes equal "
                                         "those of openpi's DROID client",
             f"{sum(x.get('ok', False) for x in g5.get('a', []) if x.get('kind') != 'scripted_source')} of "
             f"{sum(x.get('kind') != 'scripted_source' for x in g5.get('a', []))} dry runs without error, message hashes "
             f"{sum(x.get('wire_ok', 0) for x in g5.get('a', []))}/{sum(x.get('wire_checked', 0) for x in g5.get('a', []))} "
             f"equal; bytes equal in {sum(x['bytes_equal'] for x in g5.get('b', []))} of {len(g5.get('b', []))} requests",
             f(g5.get("pass"))]]
    oc = r.get("oracle_check", {})
    rows.append(["oracle in A (analyze.py)", "≥ 45 of 50 per task and form", "; ".join(
        f"{k.replace('_', ' ')} {v['success']}/{v['n']}" for k, v in oc.get("rows", {}).items()), f(oc.get("pass"))])
    return md(["check", "passes if", "measured", "passed"], rows)


def replay_line(g2: dict) -> str:
    """The replay metric: grasp-centre error (median, mm) at 1, 8, 16, 45 steps and over the whole episode."""
    t = g2.get("b", {}).get("table", {})
    if not t:
        return "–"
    names = {"sim_agent": "this robot", "franka_response": "franka_response", "zero_motion": "zero motion"}
    return "; ".join(f"{names[k]}: " + ", ".join(f"{h} {f(t[k][h]['median_mm'])}" for h in ("1", "8", "16", "45", "episode"))
                     for k in names if k in t) + \
        " (median mm at 1, 8, 16, 45 steps, episode)"


TIP_ROWS = ("zero_motion", "persistence", "pi05_droid", "pi05_droid_jointpos_polaris", "polaris_oracle")


def polaris_line(g4: dict) -> str:
    """Client parity, the oracle round trip and the tip-space rows (mean position error at k = 8) of polaris_checks.json."""
    if not g4:
        return "–"
    a, b = g4.get("client_parity", {}), g4.get("oracle_round_trip", {})
    rows = g4.get("tip_space", {}).get("rows", {})
    k8 = ", ".join(f"{k} {f(rows[k]['per_k']['pos_mean_mm'][-1])}" for k in TIP_ROWS if isinstance(rows.get(k), dict))
    return (f"client parity {a.get('passed', '–')} tests; round trip max joint error "
            f"{b.get('max_abs_joint_err_rad', float('nan')):.2e} rad over {b.get('windows')} windows; tip-space mean "
            f"error at k = 8 (mm): {k8 or '–'}")


# ------------------------------------------------------------------------------------------------ the cell
# the rows of table_pad_offset.json (bridge/scripts/table_pad_offset.py) in the table, both with the table_pad cell's
# tip alignment
OFFSET_ROWS = {"best": "the offset with the most reachable tip targets",
               "pedestal_offset_same_tip": "the pedestal cell's offset"}


def cell() -> str:
    from datagen.armswap import robotiq

    x = J("table_pad_offset.json")
    # a row whose key is missing stays in the table with empty cells
    rows = [[label, x[k]["offset"], f"{100 * x[k]['reachable_fraction']:.1f}%",
             f"{100 * x[k]['episodes_fully_reachable']:.0f}%", f"{f(x[k]['ik_err_mm_mean'])} / {f(x[k]['ik_err_mm_p95'])}"]
            if isinstance(x.get(k), dict) else [label, "–", "–", "–", "–"] for k, label in OFFSET_ROWS.items()]
    out = ["### Offset of the Enlight's base from the virtual Franka's base (table_pad_offset.json)",
           md(["offset", "offset (m)", "tip targets reachable", "episodes fully reachable", "IK error mean / p95 (mm)"], rows)]
    out.append("Sweep (x, reachable fraction): " + ", ".join(
        f"{r['offset'][0]:.3f}: {100 * r['reachable_fraction']:.1f}%" for r in x.get("x_sweep", [])))
    out.append("### Grasp centre of the simulated Robotiq (robotiq.centre_from_flange)")
    out.append(md(["pad gap (mm)", "flange to pad centre (mm)"], [[f"{1000 * g:.0f}", f"{1000 * robotiq.centre_from_flange(g):.2f}"]
                                                               for g in (robotiq.GAP_OPEN, 0.066, 0.057, 0.040, robotiq.GAP_CLOSED)]))
    rm = J("reach_maps.json")
    if rm:
        out.append("### Reach maps (reach_maps.json): fraction of the grid reachable with every grasp yaw, tool down")
        out.append(md(["height (m)"] + ["franka", "enlight", "both"], [
            [h] + [f"{100 * np.mean(rm['maps'][r][str(h)]):.1f}%" for r in ("franka", "enlight", "both")] for h in rm["heights"]]))
    return "\n\n".join(out)


# ------------------------------------------------------------------------------------------------ open loop
def open_loop() -> str:
    s = J("open_loop.json")
    out = []
    rows = []
    for t, tr in s.get("tasks", {}).items():
        ref = tr["references"]
        rows.append([t, "zero motion", "–", f(ref["zero_motion"]["dist8_median_mm"]), f(ref["zero_motion"]["dist8_p90_mm"]),
                     f(ref["zero_motion"]["gripper_agree"], 3)])
        cv = ref["constant_velocity"]
        rows.append([t, "constant velocity", f"{f(cv['cos_mean'], 3)} [{f(cv['cos_ci'][0], 3)}, {f(cv['cos_ci'][1], 3)}]",
                     f(cv["dist8_median_mm"]), f(cv["dist8_p90_mm"]), "–"])
        for m, r in tr["models"].items():
            for v in ("raw", "swapped", "grey"):
                x = r[v]
                rows.append([t, f"{m}, {v}", f"{f(x['cos_mean'], 3)} [{f(x['cos_ci'][0], 3)}, {f(x['cos_ci'][1], 3)}]",
                             f(x["dist8_median_mm"]), f(x["dist8_p90_mm"]), f(x["gripper_agree"], 3)])
    out.append(md(["task", "source", "cosine, mean [95% CI]", "step-8 distance median (mm)", "p90 (mm)", "gripper agreement"], rows))
    rows = []
    for t, tr in s.get("tasks", {}).items():
        for m, r in tr["models"].items():
            for k in ("raw-swapped", "swapped-grey", "raw-grey"):
                x = r[k]
                rows.append([t, m, k, f"{x['cos_diff_mean']:+.3f} [{x['cos_diff_ci'][0]:+.3f}, {x['cos_diff_ci'][1]:+.3f}]",
                             f"{x['dist8_diff_mean_mm']:+.1f} [{x['dist8_diff_ci_mm'][0]:+.1f}, {x['dist8_diff_ci_mm'][1]:+.1f}]",
                             f"{x['gripper_diff_mean']:+.3f} [{x['gripper_diff_ci'][0]:+.3f}, {x['gripper_diff_ci'][1]:+.3f}]"])
    out.append("Paired differences (bootstrap over the 20 episodes):")
    out.append(md(["task", "model", "difference", "cosine", "step-8 distance (mm)", "gripper agreement"], rows))
    out.append("Windows: " + "; ".join(f"{t}: {tr['points']} query points in {tr['episodes']} episodes, {tr['moving_windows']} "
                                        f"with expert motion ≥ {1000 * s['min_move_m']:.0f} mm (cosine), ghost-IK failures "
                                        f"{tr['ghost_ik_fail']}, prompts {tr.get('prompts', tr.get('prompt'))}"
                                        for t, tr in s.get("tasks", {}).items()))
    return "\n\n".join(out)


# ------------------------------------------------------------------------------------------------ closed-loop runs
def cond_rows(res: dict, model: str, conds: list[str]) -> list[list]:
    rows = []
    for t in TASKS:
        d = model_res(res, model, t)
        if not d:
            continue
        for c in conds:
            x = d.get(c)
            if not x:
                continue
            e1, e3, e2 = x.get("e1") or {}, x.get("e3") or {}, x.get("e2") or {}
            e3l, lg = x.get("e3_last") or {}, x.get("let_goes") or {}
            rows.append([t, c.replace("_", " "), kn(x),
                         f"{f(e1.get('median_3d_mm'))} / {f(e1.get('p90_3d_mm'))}" if e1 else "–",
                         f"{f(e1.get('median_h_mm'))} / {f(e1.get('p90_h_mm'))}" if e1 else "–",
                         f"{e1.get('no_attempt_min_used', '–')}" if e1 else "–",
                         f"{f(e3.get('median_mm'))} / {f(e3.get('p90_mm'))} (n {e3.get('n')})" if e3 else "–",
                         f"{f(e3l.get('median_mm'))} / {f(e3l.get('p90_mm'))} (n {e3l.get('n')}); "
                         f"{lg.get('0')} / {lg.get('1')} / {lg.get('2+')}" if e3l else "–",
                         f"{f(e2['free']['median_mm'], 2)} / {f(e2['free']['p90_mm'], 2)}" if e2.get("free") else "–",
                         f"{f(e2['near']['median_mm'], 2)} / {f(e2['near']['p90_mm'], 2)}" if e2.get("near") else "–",
                         f"{f(e2['all']['median_deg'], 2)} / {f(e2['all']['p90_deg'], 2)}" if e2.get("all") else "–",
                         f(x.get("min_tool_to_target_mm_median"))])
    return rows


HEAD = ["task", "condition", "success (Wilson 95%)", "E1 3-D median / p90 (mm)", "E1 horizontal median / p90 (mm)",
        "no grasp attempt", "E3 median / p90 (mm)", "E3 at the last let-go: median / p90 (mm); episodes with 0 / 1 / 2+ "
        "let-gos", "E2 free median / p90 (mm)", "E2 near median / p90 (mm)",
        "E2 angle median / p90 (deg)", "closest tool-to-target median (mm)"]


def ladders(res: dict, model: str, conds: list[str]) -> str:
    rows = []
    for t in TASKS:
        d = model_res(res, model, t)
        if not d:
            continue
        for c in conds:
            x = d.get(c)
            if x:
                rows.append([t, c.replace("_", " "), x["n"]] + [f"{x['ladder'][k]} (step {f(x['ladder_median_step'][k], 0)})"
                                                                 for k in LADDER[t]] + [""] * (6 - len(LADDER[t])))
    return md(["task", "condition", "n", "rung 1", "rung 2", "rung 3", "rung 4", "rung 5", "rung 6"], rows) + \
        "\n\nRungs: bowl = reached, grasped, lifted, in bowl, released and at rest, success; drawer = touched, moved 2 cm, " \
        "closed (1 cm), success. Count of episodes that reach the rung (median first step)."


def counts(res: dict, model: str, conds: list[str]) -> str:
    rows = []
    for t in TASKS:
        d = model_res(res, model, t)
        if not d:
            continue
        for c in conds:
            x = d.get(c)
            if x:
                k = x["counts"]
                kd = k.get("clip_kinds") or {}
                clip = f"{k.get('clipped_commands', '–')}" + (
                    f" ({kd.get('translation_step', 0)} / {kd.get('rotation_step', 0)} / {kd.get('workspace', 0)})" if kd else "")
                rows.append([t, c.replace("_", " "), clip, k.get("enlight_ik_failures", "–"), k.get("joint_rate_limited", "–"),
                             k.get("ghost_ik_failures", "–"), f"{k.get('force_limit_steps')} ({k.get('force_limit_episodes')} episodes)",
                             k.get("resyncs", "–"), f"{k.get('left_work_area_object')} / {k.get('left_work_area_bowl')}"])
    return md(["task", "condition", "clipped commands (by translation step / rotation step / workspace)",
               "Enlight IK failures", "joint-rate-limited steps", "ghost-IK failures", "force-limit steps", "resyncs",
               "left the work area: object / bowl"], rows) + (
        "\n\nA step can be clipped by more than one limit. Translation step = at most min(0.03 m, 0.25 m/s x 1/15 s) = "
        "16.7 mm per command from the Enlight's measured tool pose; rotation step = at most min(0.15 rad, 1.0 rad/s x "
        "1/15 s) = 0.067 rad; workspace = the profile's box, lowest tool height 2 cm above the table "
        "(bridge/configs/safety_table_pad.yaml). Joint-rate-limited steps: the Enlight's joint target was moved at most "
        "its URDF velocity limit per control step (runner.py rate_limit).")


def paired(res: dict, model: str, keys: list[str]) -> str:
    rows = []
    for t in TASKS:
        p = model_res(res, model, t).get("paired", {})
        for k in keys:
            x = p.get(k)
            if x:
                rows.append([t, k.replace("_", ", sync "), x.get("n_pairs"), ci(x.get("success_diff")),
                             ci(x.get("e1_3d_diff_mm"), nd=1) + (f" (n {x['e1_3d_diff_mm']['n']})" if x.get("e1_3d_diff_mm") else ""),
                             ci(x.get("e3_diff_mm"), nd=1) + (f" (n {x['e3_diff_mm']['n']})" if x.get("e3_diff_mm") else ""),
                             ci(x.get("e3_last_diff_mm"), nd=1) + (f" (n {x['e3_last_diff_mm']['n']})" if x.get("e3_last_diff_mm") else ""),
                             ci(x.get("min_tool_to_target_diff_mm"), nd=1)])
    return md(["task", "comparison", "seeds", "success rate difference [95% CI]", "E1 3-D difference (mm)",
               "E3 difference (mm)", "E3 at the last let-go, difference (mm)", "closest tool-to-target difference (mm)"],
              rows)


def oracle_b_success(res: dict) -> dict[str, list[int]]:
    """The oracle's successes and episodes in B per sync, summed over both tasks and both action forms."""
    tot = {s: [0, 0] for s in SYNCS}
    for m in ORACLES:
        for t in TASKS:
            for s in SYNCS:
                x = model_res(res, m, t).get(f"B_{s}")
                if x:
                    tot[s][0] += x["success"]
                    tot[s][1] += x["n"]
    return {s: v for s, v in tot.items() if v[1]}


def oracle() -> str:
    res = J("results.json")
    out = []
    for m in ORACLES:
        conds = ["A"] + [f"B_{s}" for s in SYNCS]
        out += [f"### {m}", md(HEAD, cond_rows(res, m, conds)), ladders(res, m, conds), counts(res, m, conds),
                paired(res, m, [f"A-B_{s}" for s in SYNCS])]
    tot = oracle_b_success(res)
    if tot:
        out.append("The oracle's successes in B over both tasks and forms: "
                   + "; ".join(f"sync {s} {k}/{n}" for s, (k, n) in tot.items()) + ".")
    return "\n\n".join(out)


def models() -> str:
    res = J("results.json")
    out = []
    for m in MODELS:
        if m not in res.get("models", {}):
            continue
        conds = ["A", f"B_{SYNC}", f"C_{SYNC}"]
        out += [f"### {m} (sync = {SYNC})", md(HEAD, cond_rows(res, m, conds)),
                paired(res, m, [f"B-C_{SYNC}", f"A-B_{SYNC}"]), ladders(res, m, conds), counts(res, m, conds)]
    return "\n\n".join(out)


def drawer_press() -> str:
    """Where the force-limit steps of the drawer task fall, from the logged steps of every drawer episode: the steps
    with the limit active before and after the drawer first counts as closed (opening <= 1 cm), and, over the steps
    after that, the tool point's position relative to the push point (the tool position at which the closed finger
    tips touch the handle's front face, recomputed every step): along the push direction (positive = past it, the
    tips pressed into the handle) and in height. The push direction is the handle's own horizontal displacement from
    the first step to the closing step."""
    rows = []
    for m in ORACLES + MODELS:
        for c in ("A", "B_threshold", "B_replan", "C_threshold", "C_replan"):
            fs = sorted((E / "runs" / m / "drawer" / c).glob("seed*_steps.json"))
            if not fs:
                continue
            before = after = n_closed = 0
            along, up, tc, along_f = [], [], [], []
            for fp in fs:
                st = json.loads(fp.read_text())
                cl = np.array([s["drawer_closed"] for s in st], bool)
                fa = np.array([s["force_active"] for s in st], bool)
                if not cl.any():
                    continue
                t0 = int(np.argmax(cl))
                n_closed += 1
                tc.append(t0)
                before += int(fa[:t0].sum())
                after += int(fa[t0:].sum())
                P = np.array([s["target_point"] for s in st], float)
                T = np.array([s["tcp_world"] for s in st], float)
                d = P[t0] - P[0]
                d[2] = 0.0
                if np.linalg.norm(d) < 0.02:  # the handle moved less than 2 cm: no reliable direction
                    continue
                d /= np.linalg.norm(d)
                along += list((T[t0:] - P[t0:]) @ d)
                up += list(T[t0:, 2] - P[t0:, 2])
                along_f += list((T[t0:][fa[t0:]] - P[t0:][fa[t0:]]) @ d)
            al, upa, alf = 1000 * np.array(along), 1000 * np.array(up), 1000 * np.array(along_f)
            rows.append([m, c.replace("_", " "), len(fs), n_closed, f(np.median(tc), 0) if tc else "–", before, after,
                         f"{f(np.median(al))} [{f(np.percentile(al, 10))}, {f(np.percentile(al, 90))}]" if len(al) else "–",
                         f(np.median(upa)) if len(upa) else "–", f(np.median(alf)) if len(alf) else "–"])
    return md(["model", "condition", "episodes", "closed", "closing step, median", "force-limit steps before closing",
               "force-limit steps after closing", "tool point past the push point after closing, mm: median [p10, p90]",
               "tool point above the push point after closing, mm: median",
               "tool point past the push point at the force-limit steps after closing, mm: median"], rows) + (
        "\n\nThe oracle's push ends with the tool point 2 mm in front of the handle at 5 mm opening, about 7 mm in front "
        "of the push point once the drawer is fully closed.")


def joint_speeds() -> str:
    """The Enlight's measured joint speeds in B and C, from the logged steps of every episode under runs/ (the runner
    with the joint-rate limit): steps and episodes in which some joint moved faster than its URDF velocity limit
    (bridge.core.twin.enlight_chain; speed = change of the measured angle over one control step x 15), the largest
    ratio of speed to limit, the Enlight IK failures, the largest contact force on the robot and the largest object and
    bowl speeds, and the episodes in which the object or the bowl left the work area, with how many of those left
    after such a step."""
    from bridge.core.twin import enlight_chain

    vl = enlight_chain(with_gripper=True).vel_limit
    rows = []
    root = E / "runs"
    for m in ORACLES + MODELS:
        for t in TASKS:
            for c in ("B_threshold", "B_replan", "C_replan"):
                fs = sorted((root / m / t / c).glob("seed*_steps.json"))
                if not fs:
                    continue
                over_steps = over_eps = ik = dep = dep_after = over_force = 0
                ratio_max = force_max = 0.0
                speed_max = {"obj_pos": 0.0, "bowl_pos": 0.0}
                for fp in fs:
                    st = json.loads(fp.read_text())
                    r = json.loads(fp.with_name(fp.name.replace("_steps.json", ".json")).read_text())
                    q = np.array([x["q"] for x in st], float)
                    ratio = (np.abs(np.diff(q, axis=0)) * 15.0 / vl).max(axis=1)
                    over = np.r_[False, ratio > 1.0]
                    over_steps += int(over.sum())
                    fa = np.array([bool(x["force_active"]) for x in st])
                    over_force += int((over & (fa | np.r_[False, fa[:-1]])).sum())
                    over_eps += int(over.any())
                    ratio_max = max(ratio_max, float(ratio.max()))
                    ik += sum(not x["ik_ok"] for x in st)
                    force_max = max(force_max, max(float(x["force_max"]) for x in st))
                    for key in speed_max:
                        if key in st[0]:
                            P = np.array([x[key] for x in st], float)
                            v = np.linalg.norm(np.diff(P, axis=0), axis=1) * 15.0
                            speed_max[key] = max(speed_max[key], float(v.max()))
                    lw = r["left_work_area"]
                    if lw["object"] or lw["bowl"]:
                        dep += 1
                        t_out = []
                        for key in ("obj_pos", "bowl_pos"):
                            if key in st[0]:
                                P = np.array([x[key] for x in st], float)
                                # runner.py's definition (WORK_AREA_M = 0.5 m from the start, or 5 cm below the table)
                                out = (np.linalg.norm(P[:, :2] - P[0, :2], axis=1) > 0.5) | (P[:, 2] < -0.05)
                                if out.any():
                                    t_out.append(int(np.argmax(out)))
                        if t_out and over[: min(t_out)].any():
                            dep_after += 1
                sp = (f"{f(speed_max['obj_pos'], 2)} / {f(speed_max['bowl_pos'], 2)}" if t == "bowl" else "–")
                rows.append([m, t, c.replace("_", " "), len(fs), f"{over_steps} ({over_force})", over_eps,
                             f(ratio_max, 2), ik, f(force_max, 0), sp, f"{dep} ({dep_after})"])
    return md(["model", "task", "condition", "episodes",
               "steps over a joint's speed limit (of these, with the force limit acting at that or the previous step)",
               "episodes with such steps", "largest speed / limit", "Enlight IK failures (steps)",
               "largest net contact force (N)", "largest object / bowl speed (m/s)",
               "object or bowl left the work area: episodes (after an over-limit step)"], rows) + (
        "\n\nThe joint-rate limit caps the bridge's joint target; the force limit's offset is added after it, inside the "
        "joint controller (force_limit.py), so the measured speed can still exceed a joint's limit, mostly while the "
        "force limit acts. Contact force: the force limit's measured net contact force on the robot (base links excluded), the largest "
        "value at any sub-step. Speeds: the change of position over one control step x 15, so a lower bound on the "
        "peak speed within the step.")


def main_table() -> str:
    """The main table: one row per policy (the oracle's two forms and the models) and task, with conditions A / B / C
    side by side (B and C in sync SYNC): success; the closest the grasp centre came to the target (median over
    episodes); E1 3-D and E3 medians (bowl); E2 within 10 cm of the target (median and p90 over steps); and the paired
    success differences B - C and A - B with their 95% intervals. Distances in cm."""
    res = J("results.json")
    sync = SYNC

    def cm(x):
        return f(x / 10.0) if x is not None else "–"

    rows = []
    for m in ORACLES + MODELS:
        for t in TASKS:
            d = model_res(res, m, t)
            if not d:
                continue
            xs = [d.get("A"), d.get(f"B_{sync}"), d.get(f"C_{sync}")]

            def each(fn, conds=(0, 1, 2)):
                return " / ".join(fn(xs[i]) if xs[i] else "–" for i in conds)

            succ = each(lambda x: f"{x['success']}/{x['n']}")
            closest = each(lambda x: cm(x.get("min_tool_to_target_mm_median")))
            e1 = each(lambda x: cm((x.get("e1") or {}).get("median_3d_mm"))) if t == "bowl" else "–"
            e3 = each(lambda x: cm((x.get("e3") or {}).get("median_mm"))) if t == "bowl" else "–"
            e3l = each(lambda x: cm((x.get("e3_last") or {}).get("median_mm"))) if t == "bowl" else "–"
            e2 = each(lambda x: f"{cm(x['e2']['near']['median_mm'])} ({cm(x['e2']['near']['p90_mm'])})"
                      if (x.get("e2") or {}).get("near") else "–", conds=(1, 2))
            pr = d.get("paired", {})
            rows.append([m, t, succ, closest, e1, e3, e3l, e2, ci((pr.get(f"B-C_{sync}") or {}).get("success_diff")),
                         ci((pr.get(f"A-B_{sync}") or {}).get("success_diff"))])
    return md(["policy", "task", "success A / B / C", "closest tool-to-target, median (cm) A / B / C",
               "E1 3-D median (cm) A / B / C", "E3 median (cm) A / B / C", "E3 at the last let-go, median (cm) A / B / C",
               "E2 near the target, median (p90) (cm) B / C",
               "success B − C [95% CI]", "success A − B [95% CI]"], rows) + (
        f"\n\nB and C use sync = {sync}. The oracle has no C (it sees no images). E1: the miss at the grasp attempt; E3: "
        "the object's distance from the bowl's centre when first let go; at the last let-go: the same at the episode's "
        "last let-go (the models often let go and grasp again); E2: the virtual Franka's grasp centre against the "
        "Enlight's actual one, over the steps within 10 cm of the target.")


SECTIONS = {"main": main_table, "models": models, "oracle": oracle, "open_loop": open_loop, "drawer": drawer_press,
            "speeds": joint_speeds, "checks": checks, "cell": cell}


def main() -> None:
    global SYNC
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", default="all", choices=["all", *SECTIONS])
    ap.add_argument("--sync", default=SYNC, choices=SYNCS, help="the sync of B and C (runner.py)")
    args = ap.parse_args()
    SYNC = args.sync
    for k, fn in SECTIONS.items():
        if args.section in ("all", k):
            print(f"## {k}\n\n{fn()}\n")


if __name__ == "__main__":
    main()
