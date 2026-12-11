"""Gallery step 2: one outcome class per episode, by rule on the logged per-step values (never by eye), plus tags, the
event step that the still sheets show, and the one-line description under each clip.

Steps are numbered 1..L (L = the episode's length); frame t of a clip is the state after t steps (frame 0 = the reset).
"Held" (the object is grasped) is the task's stricter grasp test, grasp_valid (datagen/tasks/put_in_bowl.py): both pads
press on the object within 45 deg of the closing direction and the pad gap is at least 0.7 x the object's smallest
width. (The task's is_grasped, ManiSkill's test, also counts closed fingers pressed onto the object.)

Put-in-bowl, the first rule that matches wins (the operational test in brackets):
  S-kept         success at some step and at the last step [success(L)];
  S-undone       success at some step, not at the last step [records the first step after the first success at which
                 a condition is false, and which];
  bowl-thrown    no success; the bowl or the object left the work area, and the BOWL was the
                 first body to move faster than 1 m/s, at or before the first step outside it [the PPO evaluation's
                 object_left_work_area: the object more than 0.5 m from the bowl horizontally or more than 5 cm below
                 the table top; records the first step faster than 1 m/s and what touched the bowl then or one step
                 before; when both pass 1 m/s in the same step, the bowl counts first];
  object-thrown  as bowl-thrown, but the OBJECT was the first body faster than 1 m/s;
  left-slowly    no success; left the work area, but neither body moved faster than 1 m/s up to
                 the first step outside it;
  no-grasp       the object was never held, and the closed fingers never pressed on it [grasp_valid and is_grasped
                 never true];
  bad-grasp      never held, but the closed fingers pressed on it at some step [is_grasped,
                 ManiSkill's test, true at some step; grasp_valid never];
  not-delivered  held, never inside the bowl, and still held at the last step [the task's obj_in_bowl never true];
  dropped        held, never inside the bowl, and not held at the last step;
  not-released   inside the bowl only while held [obj_in_bowl only at steps at which it is held];
  not-resting    inside the bowl while not held at some step, but never at rest in the bowl while not held
                 [obj_rests_in_bowl and not held never true];
  not-cleared    at rest in the bowl while not held at some step, but the gripper was
                 never clear of the object at those steps [gripper_clear never true when obj_rests_in_bowl and not held];
  not-finished   at rest in the bowl while not held, and clear at some of those steps, but all conditions never true
                 in one step [success_now never true];
  not-held       all conditions true at some step, never for 5 consecutive steps [longest run of success_now < 5];
  other          none of the above (only inconsistent logs: success_now true for 5 consecutive steps without success).
Close-drawer:
  S-kept, S-undone as above [S-undone records whether the drawer re-opened (> 1 cm) or the robot moved (a joint faster
                 than 0.2 rad/s), or both, at the first step after success at which a condition is false];
  no-contact     the robot never touched the drawer [no contact force > 1e-3 N between a robot link and the drawer
                 link: front, handle, sides];
  not-closed     touched it, never within 1 cm of closed [records the smallest opening];
  not-still      within 1 cm of closed at some step, but never closed and still for 5 consecutive steps;
  other          none of the above (only inconsistent logs, as for the bowl).
X1 (the RL roll-outs): the roll-out filter's verdict, `kept` or `smoothness-rejected`.
Tags: M1-M3 the generator's own label and whether the episode was kept; bowl runs `bowl pushed > 5 cm` (largest
horizontal displacement of the bowl from its reset position); every failure `late` (it reached its furthest stage in
its last 20 steps: stage ladder bowl held -> in bowl -> in bowl not held -> at rest not held -> all conditions; drawer
touched -> within 1 cm -> within 1 cm and still).
"""

from __future__ import annotations

import numpy as np

BOWL_CLASSES = ["S-kept", "S-undone", "bowl-thrown", "object-thrown", "left-slowly", "no-grasp", "bad-grasp",
                "not-delivered", "dropped", "not-released", "not-resting", "not-cleared", "not-finished", "not-held",
                "other"]
DRAWER_CLASSES = ["S-kept", "S-undone", "no-contact", "not-closed", "not-still", "other"]
X1_CLASSES = ["kept", "smoothness-rejected"]
SUCCESS_CLASSES = ("S-kept", "S-undone", "kept", "smoothness-rejected")
TOUCH_N = 1e-3
FAST = 1.0  # m/s
PUSHED_M = 0.05
LATE_STEPS = 20
BOWL_CONDS = [("obj_rests_in_bowl", "object at rest in the bowl"), ("gripper_open", "gripper open"),
              ("gripper_clear", "gripper clear of the object"), ("is_robot_static", "robot still")]
DRAWER_CONDS = [("drawer_closed", "drawer within 1 cm of closed"), ("is_robot_static", "robot still")]

RULES = {
    "S-kept": "success (all conditions true for 5 consecutive steps) at some step, and at the last step",
    "S-undone": "success at some step, but not at the last step",
    "bowl-thrown": "no success; the bowl or the object left the work area (object more than 0.5 m from the bowl "
                   "horizontally, or more than 5 cm below the table top) at some step, and the first body to move "
                   "faster than 1 m/s, at or before the first step outside it, was the bowl (the bowl counts first if "
                   "both pass 1 m/s in the same step)",
    "object-thrown": "as bowl-thrown, but the first body faster than 1 m/s was the object",
    "left-slowly": "no success; left the work area as for bowl-thrown, but neither body moved faster than 1 m/s up "
                   "to the first step outside it",
    "no-grasp": "the object was never held (grasp_valid: both pads press on it within 45 deg of the closing direction, "
                "pad gap at least 0.7 x its smallest width) and the closed fingers never pressed on it (is_grasped, "
                "ManiSkill's test: at least 0.5 N on both pads within 85 deg)",
    "bad-grasp": "never held (grasp_valid never true), but the closed fingers pressed on it (is_grasped) at some step",
    "not-delivered": "held at some step, never inside the bowl (obj_in_bowl: centre within 65 mm of the bowl axis, "
                     "below the rim + its resting height, touching the bowl, not the table), and still held at the last "
                     "step",
    "dropped": "held at some step, never inside the bowl, and not held at the last step",
    "not-released": "inside the bowl only at steps at which it was held",
    "not-resting": "inside the bowl while not held at some step, but never at rest in the bowl (speed < 0.05 m/s and "
                   "< 1 rad/s) while not held",
    "not-cleared": "at rest in the bowl while not held at some step, but the gripper was never clear of it at those "
                   "steps (clear: no gripper-object contact and the tool at least 3 cm above the object's highest point)",
    "not-finished": "at rest in the bowl while not held, and clear at some of those steps, but never with the gripper "
                    "open (pad gap at least the object's smallest width + 10 mm) and clear and the robot still (arm "
                    "joints at most 0.2 rad/s) in the same step",
    "not-held": "all success conditions true in one step at some step, never for 5 consecutive steps",
    "other": "none of the rules above (only possible with inconsistent logs)",
    "no-contact": "no success; the robot never touched the drawer (contact force above 1e-3 N between a robot link and "
                  "the drawer's moving part)",
    "not-closed": "touched the drawer, but it was never within 1 cm of closed",
    "not-still": "within 1 cm of closed at some step, but never closed and still (arm joints at most 0.2 rad/s) for 5 "
                 "consecutive steps",
    "kept": "succeeded and passed every filter of the roll-out, smoothness included (the roll-out's verdict)",
    "smoothness-rejected": "succeeded, rejected only by the smoothness filter: 95th percentile of |second difference| "
                           "of the commanded tool position above the bound (the roll-out's verdict)",
}
PLAIN = {
    "S-kept": "The task succeeded and was still succeeded at the end.",
    "S-undone": "The task succeeded, but at the end it no longer was.",
    "bowl-thrown": "The bowl was knocked out of the work area (the bowl moved fast first).",
    "object-thrown": "The object was flung out of the work area (the object moved fast first).",
    "left-slowly": "The bowl or the object left the work area without being knocked fast (for example, carried away).",
    "no-grasp": "The robot never closed its fingers on the object.",
    "bad-grasp": "The fingers closed on the object, but never in a valid grasp.",
    "not-delivered": "The robot held the object until the end but never got it into the bowl.",
    "dropped": "The robot held the object, then lost or released it outside the bowl.",
    "not-released": "The object was in the bowl only while the gripper still held it.",
    "not-resting": "The object was let go in the bowl but never came to rest there.",
    "not-cleared": "The object rested in the bowl, but the gripper never got clear of it.",
    "not-finished": "The object rested in the bowl and the gripper got clear, but never open, clear and still at once.",
    "not-held": "Every condition held at once, but never for the 5 steps that success needs.",
    "other": "None of the other descriptions fits.",
    "no-contact": "The robot never touched the drawer.",
    "not-closed": "The robot touched the drawer but never got it within 1 cm of closed.",
    "not-still": "The drawer got within 1 cm of closed, but the robot did not stay still with it for 5 steps.",
    "kept": "A roll-out that passed every filter and went into the dataset.",
    "smoothness-rejected": "A successful roll-out that the smoothness filter rejected.",
}


def first(x: np.ndarray) -> int:
    """1-based step of the first True, or 0."""
    i = np.flatnonzero(x)
    return int(i[0]) + 1 if len(i) else 0


def longest_run(x: np.ndarray) -> tuple[int, int]:
    """(length, 1-based start step) of the longest run of True."""
    best, start, cur, cs = 0, 0, 0, 0
    for i, v in enumerate(x):
        if v:
            if cur == 0:
                cs = i + 1
            cur += 1
            if cur > best:
                best, start = cur, cs
        else:
            cur = 0
    return best, start


def ep_view(arr: dict, j: int) -> dict:
    """Episode j of a run's arrays, cut to its length."""
    L = int(arr["length"][j])
    out = {"L": L, "seed": int(arr["seed"][j])}
    for k, v in arr.items():
        if k in ("length", "seed"):
            continue
        if k.startswith("meta_") or k.endswith("_p0") or k.startswith("gen_") or v.ndim == 1:
            out[k] = v[j]
        elif k.endswith("md5"):
            out[k] = v[j, :L + 1]
        else:
            out[k] = v[j, :L]
    return out


def touched_drawer(e: dict) -> np.ndarray:
    return (e["c_drawer_tips"] + e["c_drawer_gbase"] + e["c_drawer_links"]) > TOUCH_N


def bowl_stages(e: dict) -> list[np.ndarray]:
    held = e["grasp_valid"].astype(bool)
    inb = e["obj_in_bowl"].astype(bool)
    return [held, inb, inb & ~held, e["obj_rests_in_bowl"].astype(bool) & ~held, e["success_now"].astype(bool)]


def drawer_stages(e: dict) -> list[np.ndarray]:
    closed = e["drawer_closed"].astype(bool)
    return [touched_drawer(e), closed, e["success_now"].astype(bool)]


def left_step(e: dict) -> int:
    return first(e["left_work_area"].astype(bool))


def classify_bowl(e: dict) -> str:
    succ = e["success"].astype(bool)
    if e["L"] == 0:
        return "other"
    if succ.any():
        return "S-kept" if succ[-1] else "S-undone"
    lw = left_step(e)
    if lw:
        s, b, _ = fast_step(e)
        if s and s <= lw:
            return "bowl-thrown" if b == "bowl" else "object-thrown"
        return "left-slowly"
    held, inb, inb_free, rest_free, now = bowl_stages(e)
    if not held.any():
        return "bad-grasp" if e["is_grasped"].astype(bool).any() else "no-grasp"
    if not inb.any():
        return "not-delivered" if held[-1] else "dropped"
    if not inb_free.any():
        return "not-released"
    if not rest_free.any():
        return "not-resting"
    if not (e["gripper_clear"].astype(bool) & rest_free).any():
        return "not-cleared"
    if not now.any():
        return "not-finished"
    if longest_run(now)[0] < 5:
        return "not-held"
    return "other"


def classify_drawer(e: dict) -> str:
    if e["L"] == 0:
        return "other"
    succ = e["success"].astype(bool)
    if succ.any():
        return "S-kept" if succ[-1] else "S-undone"
    touch, closed, now = drawer_stages(e)
    if not touch.any():
        return "no-contact"
    if not closed.any():
        return "not-closed"
    if longest_run(now)[0] < 5:
        return "not-still"
    return "other"


def broke(e: dict, task: str) -> tuple[int, list[str]]:
    """S-undone: the first step after the first success at which a condition is false, and the conditions false then."""
    a = first(e["success"])
    now = e["success_now"].astype(bool)
    later = np.flatnonzero(~now[a:])
    b = a + int(later[0]) + 1 if len(later) else e["L"]
    return b, cond_names(e, b, task)


def classify(e: dict, task: str, run: str = "") -> str:
    if run == "X1":
        return "kept" if bool(e["gen_kept"]) else "smoothness-rejected"
    return classify_bowl(e) if task == "bowl" else classify_drawer(e)


def furthest(e: dict, task: str) -> tuple[int, int]:
    """(furthest stage index reached, 1 = first stage; 0 = none) and the 1-based step it was first reached."""
    st = bowl_stages(e) if task == "bowl" else drawer_stages(e)
    best, step = 0, 0
    for k, s in enumerate(st, start=1):
        if s.any():
            best, step = k, first(s)
    return best, step


def fast_step(e: dict) -> tuple[int, str, float]:
    """First step at which the bowl or the object moved faster than FAST, which body, and its speed."""
    sb = first(e["bowl_speed"] > FAST)
    so = first(e["obj_speed"] > FAST)
    cand = [(s, b) for s, b in ((sb, "bowl"), (so, "object")) if s]
    if not cand:
        return 0, "", 0.0
    s, b = min(cand)
    return s, b, float(e[f"{'bowl' if b == 'bowl' else 'obj'}_speed"][s - 1])


def touching(e: dict, body: str, step: int) -> list[str]:
    """What touched `body` (bowl | obj) at `step` or the step before (1-based)."""
    names = {"obj": "the object", "bowl": "the bowl", "tips": "the finger tips", "gbase": "the gripper base",
             "links": "other robot links", "table": "the table"}
    other = "bowl" if body == "obj" else "obj"
    keys = [(other, f"c_obj_bowl"), ("tips", f"c_{body}_tips"), ("gbase", f"c_{body}_gbase"),
            ("links", f"c_{body}_links"), ("table", f"c_{body}_table")]
    out = []
    for nm, k in keys:
        v = e[k][max(step - 2, 0):step]
        if (v > TOUCH_N).any():
            out.append(names[nm])
    return out


def event_step(e: dict, cls: str, task: str) -> tuple[int, str]:
    """The step the still sheet centres on, and why (1-based; 0 = the reset)."""
    L = e["L"]
    if cls == "S-kept":
        return first(e["success"]), "first success"
    if cls == "S-undone":
        return broke(e, task)[0], "first step after success at which a condition is false"
    if cls in ("not-held", "not-still") and e["success_now"].astype(bool).any():
        n, start = longest_run(e["success_now"].astype(bool))
        b = start + n
        return (b, "first step after the longest run of all conditions at which one is false") if b <= L else \
            (L, "last step (the longest run of all conditions reached the end)")
    if cls in ("bowl-thrown", "object-thrown"):
        s, b, _ = fast_step(e)
        return s, f"the {'bowl' if b == 'bowl' else 'object'} first faster than 1 m/s"
    if cls == "dropped":
        last = int(np.flatnonzero(e["grasp_valid"].astype(bool))[-1]) + 1
        return min(last + 1, e["L"]), "first step after the last step at which the object was held"
    if cls == "left-slowly":
        return left_step(e), "first step outside the work area"
    if cls == "bad-grasp":
        return first(e["is_grasped"]), "first step the closed fingers press on the object"
    if cls == "not-resting":
        return first(bowl_stages(e)[2]), "first step in the bowl not held"
    if cls in ("not-cleared", "not-finished"):
        return first(bowl_stages(e)[3]), "first step at rest in the bowl not held"
    if cls in ("kept", "smoothness-rejected") and "cmd_tcp" in e and len(e["cmd_tcp"]) >= 3:
        p = e["cmd_tcp"][:, :3].astype(float)
        d2 = np.linalg.norm(p[2:] - 2 * p[1:-1] + p[:-2], axis=1)
        return int(np.argmax(d2)) + 2, "largest second difference of the commanded tool position"
    return L, "last step"


def cond_names(e: dict, step: int, task: str) -> list[str]:
    conds = BOWL_CONDS if task == "bowl" else DRAWER_CONDS
    return [nm for k, nm in conds if not bool(e[k][step - 1])]


def tags(e: dict, cls: str, task: str, run: str) -> list[str]:
    t = []
    if run in ("M1", "M2", "M3"):
        lab = str(e.get("gen_cls", ""))
        t.append(f"generator: {lab.replace('_', ' ') if lab else 'success'}")
        t.append("kept" if bool(e.get("gen_kept", False)) else "not kept")
    if task == "bowl" and e["L"] > 0:
        d = np.linalg.norm(e["bowl_p"][:, :2] - e["bowl_p0"][None, :2], axis=1).max()
        if d > PUSHED_M:
            t.append("bowl pushed > 5 cm")
    if cls not in SUCCESS_CLASSES and e["L"] > 0:
        k, s = furthest(e, task)
        if k > 0 and s >= e["L"] - LATE_STEPS + 1:
            t.append("late")
    return t


def describe(e: dict, cls: str, task: str, run: str = "", extra: dict | None = None) -> str:
    """One line, by rule, from the logged values."""
    L = e["L"]
    if L == 0:
        return "no step was taken (the generator found no solution before moving)"
    cm = lambda x: f"{100 * float(x):.1f} cm"  # noqa: E731
    if run == "X1":
        sm = (extra or {}).get("smoothness")
        bound = (extra or {}).get("bound")
        s, _ = event_step(e, cls, task)
        return (f"success at step {L}; smoothness {sm:.2f} mm/step² (bound {bound:.2f}); largest second difference of "
                f"the commanded tool position at step {s}")
    if cls == "S-kept":
        a = first(e["success"])
        return f"success from step {a}; still true at the last step, {L}"
    if cls == "S-undone":
        a = first(e["success"])
        b, names = broke(e, task)
        what = ", ".join(names) or "the 5-step hold"
        end = ", ".join(cond_names(e, L, task))
        return f"success at step {a}; at step {b} no longer true: {what}" + (f"; at the end not true: {end}" if end else "")
    if task == "bowl":
        held, inb, inb_free, rest_free, now = bowl_stages(e)
        if cls in ("bowl-thrown", "object-thrown"):
            s, b, v = fast_step(e)
            body = "bowl" if b == "bowl" else "obj"
            d_b = float(np.linalg.norm(e["bowl_p"][:, :2] - e["bowl_p0"][None, :2], axis=1).max())
            d_o = float(np.linalg.norm(e["obj_p"][:, :2] - e["obj_p0"][None, :2], axis=1).max())
            who = touching(e, body, s)
            return (f"step {s}: {'bowl' if b == 'bowl' else 'object'} speed {v:.1f} m/s while "
                    f"{', '.join(who) if who else 'nothing'} touch{'es' if len(who) == 1 else ''} it; largest "
                    f"displacement: bowl {d_b:.2f} m, object {d_o:.2f} m")
        if cls == "left-slowly":
            lw = left_step(e)
            d_b = float(np.linalg.norm(e["bowl_p"][:, :2] - e["bowl_p0"][None, :2], axis=1).max())
            d_o = float(np.linalg.norm(e["obj_p"][:, :2] - e["obj_p0"][None, :2], axis=1).max())
            vmax = float(max(e["bowl_speed"][:lw].max(), e["obj_speed"][:lw].max()))
            return (f"step {lw}: outside the work area, the object {'held' if held[lw - 1] else 'not held'}; fastest "
                    f"body speed until then {vmax:.2f} m/s; largest displacement: bowl {d_b:.2f} m, object {d_o:.2f} m")
        if cls == "bad-grasp":
            pr = e["is_grasped"].astype(bool)
            small = int((pr & (e["gap"] < 0.7 * float(e["meta_obj_min_width"]))).sum())
            return (f"never held by the strict test; closed fingers pressed on it at {int(pr.sum())} steps from step "
                    f"{first(pr)}; pad gap below 0.7 x the object's width ({0.7 * 1000 * float(e['meta_obj_min_width']):.0f}"
                    f" mm) at {small} of them")
        if cls == "no-grasp":
            k = int(np.argmin(e["tcp_obj_dist"])) + 1
            pressed = int(e["is_grasped"].astype(bool).sum())
            return (f"never held; the tool came within {cm(e['tcp_obj_dist'][k - 1])} of the object's centre at step {k}"
                    + (f"; closed fingers pressed on it at {pressed} steps (ManiSkill's grasp test)" if pressed else ""))
        if cls in ("not-delivered", "dropped"):
            g = first(held)
            last = int(np.flatnonzero(held)[-1]) + 1
            k = int(np.argmin(e["obj_bowl_xy"])) + 1
            lift = float(e["obj_p"][-1, 2] - e["meta_obj_rest_z"])
            return (f"held from step {g}" + ("" if held[-1] else f", last held at step {last}") + "; closest to the "
                    f"bowl's centre {cm(e['obj_bowl_xy'][k - 1])} at step {k}; at the end "
                    f"{'still held' if held[-1] else 'not held'}, {cm(lift)} above its resting height, "
                    f"{cm(e['obj_bowl_xy'][-1])} from the bowl's centre")
        if cls == "not-released":
            i = first(inb)
            return (f"inside the bowl from step {i}, only while held; at the last step "
                    f"{'still held' if held[-1] else 'not held, outside the bowl'}, commanded pad gap "
                    f"{1000 * float(e['gap_cmd'][-1]):.0f} mm, measured {1000 * float(e['gap'][-1]):.0f} mm")
        if cls == "not-resting":
            r = first(inb_free)
            return (f"in the bowl, not held, at step {r}; never at rest there; at the end "
                    f"{cm(e['obj_bowl_xy'][-1])} from the bowl's centre, "
                    f"{'in the bowl' if inb[-1] else 'not in the bowl'}")
        if cls == "not-cleared":
            r, m = first(rest_free), rest_free
            touch = (e["c_obj_tips"] + e["c_obj_gbase"]) > TOUCH_N
            low = ~touch & ~e["gripper_clear"].astype(bool)
            return (f"at rest in the bowl, not held, from step {r} ({int(m.sum())} steps); at those steps the gripper "
                    f"touched the object at {int((touch & m).sum())} and was less than 3 cm above it, not touching, at "
                    f"{int((low & m).sum())}; gripper open at {int((e['gripper_open'].astype(bool) & m).sum())}")
        if cls == "not-finished":
            r, m = first(rest_free), rest_free
            parts = [f"{nm} {int((e[k].astype(bool) & m).sum())}" for k, nm in BOWL_CONDS[1:]]
            return f"at rest in the bowl, not held, from step {r} ({int(m.sum())} steps); of those steps: " + ", ".join(parts)
        if cls == "not-held":
            n = int(now.sum())
            run_len, start = longest_run(now)
            b, _ = event_step(e, cls, task)
            end = ", ".join(cond_names(e, b, task)) if b <= L and not now[b - 1] else ""
            return (f"all conditions true at {n} steps, longest run {run_len} from step {start} (5 needed)"
                    + (f"; at step {b} no longer true: {end}" if end else "; the episode ended"))
        return "no rule-based description"
    touch, closed, now = drawer_stages(e)
    if cls == "no-contact":
        k = int(np.argmin(e["tcp_push_dist"])) + 1
        cab = (e["c_cabinet_tips"] + e["c_cabinet_gbase"] + e["c_cabinet_links"] > TOUCH_N).any()
        return (f"never touched the drawer; the tool came within {cm(e['tcp_push_dist'][k - 1])} of the push point at "
                f"step {k}" + ("; it touched the cabinet" if cab else ""))
    if cls == "not-closed":
        t = first(touch)
        k = int(np.argmin(e["opening"])) + 1
        return (f"first touched the drawer at step {t}; smallest opening {cm(e['opening'][k - 1])} at step {k} "
                f"(1 cm needed); {cm(e['opening'][-1])} at the end")
    if cls == "not-still":
        c = first(closed)
        run_len, start = longest_run(now)
        q = float(e["qvel_max"][closed].min())
        return (f"within 1 cm of closed from step {c} ({int(closed.sum())} steps); closed and still for at most "
                f"{run_len} consecutive steps (5 needed); slowest the fastest arm joint got while closed: {q:.2f} rad/s "
                f"(0.2 needed)")
    return "no rule-based description"


def classify_run(arr: dict, task: str, run: str, extra_rows: dict | None = None) -> list[dict]:
    """One row per episode: seed, class, tags, event step, description, length, first success step, success at end."""
    rows = []
    for j in range(len(arr["seed"])):
        e = ep_view(arr, j)
        cls = classify(e, task, run)
        ex = (extra_rows or {}).get(e["seed"])
        ev, why = event_step(e, cls, task)
        row_broke = broke(e, task)[1] if cls == "S-undone" else []
        rows.append({"seed": e["seed"], "class": cls, "tags": tags(e, cls, task, run), "event_step": ev, "broke": row_broke,
                     "event": why, "what": describe(e, cls, task, run, ex), "length": e["L"],
                     "first_success": first(e["success"]) if e["L"] else 0,
                     "success_once": bool(e["success"].any()) if e["L"] else False,
                     "success_at_end": bool(e["success"][-1]) if e["L"] else False})
    return rows
