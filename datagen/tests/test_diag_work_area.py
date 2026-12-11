"""datagen/rl/diag_work_area.py: the classes of a flagged episode and the summary (no simulation)."""

from datagen.rl.diag_work_area import classify, summarise


def _row(seed, flag, obj_disp=0.0, bowl_disp=0.0, obj_z=0.02, bowl_fast=None, obj_fast=None, v_bowl=0.0, v_obj=0.0):
    return {"seed": seed, "success_once": False, "flag_left_work_area": flag, "obj_disp_max_m": obj_disp,
            "bowl_disp_max_m": bowl_disp, "obj_z_min_m": obj_z, "bowl_z_min_m": 0.0, "obj_speed_max_m_s": v_obj,
            "bowl_speed_max_m_s": v_bowl, "obj_fast": obj_fast, "bowl_fast": bowl_fast}


def _snap(obj_n, tips_n):
    keys = ("other_body", "finger_tips", "gripper_base", "other_robot_links", "table")
    c = {k: 0.0 for k in keys}
    c.update(other_body=obj_n, finger_tips=tips_n)
    return {"step": 70, "speed_m_s": 12.0, "contact_N": c, "contact_prev_N": dict(c), "grasped_prev": True,
            "pad_gap_prev_mm": 38.0}


def test_classify():
    assert classify(_row(0, True, bowl_disp=12.0)) == ["bowl_moved"]
    assert classify(_row(0, True, obj_disp=0.7, obj_z=-0.9)) == ["object_moved", "object_below_table"]
    assert classify(_row(0, False)) == []


def test_summarise():
    rows = [_row(0, True, bowl_disp=50.0, v_bowl=15.0, bowl_fast=_snap(30.0, 0.0)),
            _row(1, True, bowl_disp=3.0, v_bowl=8.0, bowl_fast=_snap(0.0, 5.0)),
            _row(2, True, obj_disp=0.8, obj_z=-0.9, v_obj=3.0, obj_fast=_snap(0.0, 2.0)),
            _row(3, False)]
    s = summarise(rows, fast=1.0)
    assert s["flagged"] == 3 and s["flagged_classes"] == {"bowl_moved": 2, "object_moved+object_below_table": 1}
    assert s["bowl_peak_speed_above_fast_frac"] == 0.5
    b = s["bowl_first_fast_in_flagged"]
    assert b["n"] == 2 and b["touching_other_body_frac"] == 0.5 and b["touching_finger_tips_frac"] == 0.5
    assert s["object_first_fast_in_flagged"]["n"] == 1
    assert s["flagged_with_bowl_moved"] == 2 and s["flagged_with_object_moved_or_below"] == 1
    assert s["success_once_in_flagged"] == 0 and s["unflagged"] == 1 and s["success_once_frac_in_unflagged"] == 0.0
