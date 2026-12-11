"""The runs of the case gallery: what each one is, where the artifacts of its original evaluation are, and the numbers
of that evaluation (field "expected"). The collectors repeat each evaluation and compare it with those artifacts."""

from __future__ import annotations

import os
import pathlib

BOWL, DRAWER = "EnlightPutInBowl-v1", "EnlightCloseDrawer-v1"

# id -> definition. kind: analytical | ppo | dp | x1
RUNS: dict[str, dict] = {
    "M1": dict(task="drawer", kind="analytical", env_id=DRAWER, level=None, behaviour="analytical generator",
               log_name="drawer", num_procs=3, expected="kept 495/500; missed placement 1, time-out 4"),
    "M2": dict(task="bowl", kind="analytical", env_id=BOWL, level="L2", behaviour="analytical generator",
               log_name="bowl_L2", num_procs=7, expected="kept 490/500; missed placement 1, time-out 9"),
    "M3": dict(task="bowl", kind="analytical", env_id=BOWL, level="L0", behaviour="analytical generator",
               log_name="bowl_L0", num_procs=6, expected="kept 496/500; time-out 4"),
    "P1": dict(task="drawer", kind="ppo", env_id=DRAWER, level=None, behaviour="PPO, run drawer_ppo, checkpoint 76",
               checkpoint="runs/drawer_ppo/ckpt_76.pt", env_kwargs={}, eval_json="ppo/eval_drawer_ckpt76.json",
               expected="success_once 0.9935; at end 0.748"),
    "P2": dict(task="bowl", kind="ppo", env_id=BOWL, level="L0", behaviour="PPO, run bowl_L0_ppo_demo, checkpoint 126",
               checkpoint="runs/bowl_L0_ppo_demo/ckpt_126.pt", env_kwargs={"level": "L0", "reward_version": 2},
               eval_json="ppo/eval_bowl_L0_demo.json", expected="0.1065; at end 0.046; object_left_work_area 0.173"),
    "S1": dict(task="drawer", kind="dp", exp="analytical_drawer_s1", behaviour="Diffusion Policy, state input, seed 1",
               expected="1.000 (at end 0.990)"),
    "S2": dict(task="drawer", kind="dp", exp="analytical_drawer_s2", behaviour="Diffusion Policy, state input, seed 2",
               expected="1.000 (0.990)"),
    "S3": dict(task="bowl", kind="dp", exp="analytical_bowl_L0_s1", behaviour="Diffusion Policy, state input, seed 1",
               expected="0.855 (0.065)"),
    "S4": dict(task="bowl", kind="dp", exp="analytical_bowl_L0_s2", behaviour="Diffusion Policy, state input, seed 2",
               expected="0.565 (0.025)"),
    "I1": dict(task="drawer", kind="dp", exp="rgb_analytical_drawer_s1", rgb=True,
               behaviour="Diffusion Policy, image input, seed 1", expected="0.805 (0.780)"),
    "I2": dict(task="bowl", kind="dp", exp="rgb_analytical_bowl_L0_s1", rgb=True,
               behaviour="Diffusion Policy, image input, seed 1", expected="0.030 (0.030)"),
    "X1": dict(task="drawer", kind="x1", env_id=DRAWER, level=None,
               behaviour="PPO roll-outs for the dataset and their smoothness filter (CPU)",
               rollout_json="ppo/rollout_drawer.json", checkpoint="runs/drawer_ppo/ckpt_76.pt",
               expected="25,827 successes in 26,000; 1,063 kept at 6.348 mm/step^2"),
}
ORDER = ["P2", "S3", "S4", "I2", "M3", "M2", "P1", "S1", "S2", "I1", "M1", "X1"]  # bowl runs first
RUN_ORDER = ["M1", "M2", "M3", "P1", "P2", "S1", "S2", "S3", "S4", "I1", "I2", "X1"]


def dg() -> pathlib.Path:
    return pathlib.Path(os.environ["DG"])


def data_dir() -> pathlib.Path:
    p = dg() / "gallery" / "data"
    p.mkdir(parents=True, exist_ok=True)
    return p


def logs() -> pathlib.Path:
    return pathlib.Path(os.environ["DG_LOGS"])
