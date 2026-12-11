"""Toolchain check: the GPU simulation backend steps a built-in task; off-screen rendering returns non-empty RGB
images on GPU_ID with both the CPU and the GPU simulation backend; mplib imports.

Writes $DG_LOGS/toolchain/toolchain.json and sample PNGs beside it. Prints the result.
"""

from __future__ import annotations

import json
import os
import pathlib
import time

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch

import mani_skill.envs  # noqa: F401  (registers the built-in tasks)
from datagen.utils.gpu import require_gpu_memory

OUT = pathlib.Path(os.environ["DG_LOGS"]) / "toolchain"
OUT.mkdir(parents=True, exist_ok=True)


def to_np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def check_images(obs, tag):
    res = {}
    for cam, d in obs["sensor_data"].items():
        rgb = to_np(d["rgb"])
        res[cam] = {
            "shape": list(rgb.shape),
            "dtype": str(rgb.dtype),
            "min": int(rgb.min()),
            "max": int(rgb.max()),
            "std": float(rgb.astype(np.float32).std()),
            "nonempty": bool(rgb.size > 0 and rgb.max() > 0 and rgb.astype(np.float32).std() > 1.0),
        }
        imageio.imwrite(OUT / f"{tag}_{cam}.png", rgb[0])
    return res


def main():
    snap = require_gpu_memory(4.0)
    import sapien

    result = {"gpu_before": snap, "sapien": sapien.__version__, "torch": torch.__version__}
    # 1. GPU simulation backend steps a built-in task.
    t0 = time.time()
    env = gym.make("PickCube-v1", num_envs=256, sim_backend="physx_cuda", obs_mode="state", control_mode="pd_joint_delta_pos")
    obs, _ = env.reset(seed=0)
    q0 = to_np(env.unwrapped.agent.robot.get_qpos()).copy()
    steps = 50
    t1 = time.time()
    for _ in range(steps):
        obs, rew, term, trunc, info = env.step(env.action_space.sample())
    torch.cuda.synchronize()
    t2 = time.time()
    q1 = to_np(env.unwrapped.agent.robot.get_qpos())
    result["gpu_sim"] = {
        "task": "PickCube-v1",
        "num_envs": 256,
        "sim_device": str(env.unwrapped.backend.sim_device),
        "obs_device": str(obs.device),
        "steps": steps,
        "finite_obs": bool(torch.isfinite(obs).all().item()),
        "joint_motion_rad_mean": float(np.abs(q1 - q0).mean()),
        "env_steps_per_s": 256 * steps / (t2 - t1),
        "build_s": t1 - t0,
        "pass": bool(torch.isfinite(obs).all().item() and np.abs(q1 - q0).mean() > 1e-3),
    }
    env.close()
    del env
    # 2. Off-screen RGB rendering on both simulation backends.
    for backend, n in [("physx_cpu", 1), ("physx_cuda", 8)]:
        env = gym.make("PickCube-v1", num_envs=n, sim_backend=backend, render_backend="sapien_cuda", obs_mode="rgb")
        obs, _ = env.reset(seed=0)
        for _ in range(3):
            obs, *_ = env.step(env.action_space.sample())
        rdev = env.unwrapped.backend.render_device
        imgs = check_images(obs, f"rgb_{backend}")
        result[f"render_{backend}"] = {
            "num_envs": n,
            "render_backend": env.unwrapped.backend.render_backend,
            "render_device": str(rdev),
            "render_device_name": getattr(rdev, "name", None),
            "cameras": imgs,
            "pass": all(v["nonempty"] for v in imgs.values()),
        }
        env.close()
        del env
    # Which Vulkan device renders: SAPIEN's device list (the CUDA device is the NVIDIA GPU).
    try:
        result["sapien_render_devices"] = [str(d) for d in sapien.render.get_device_summary().splitlines()]
    except Exception as e:  # noqa: BLE001
        result["sapien_render_devices"] = f"unavailable: {e!r}"
    # 3. mplib imports.
    import mplib

    result["mplib"] = {"version": getattr(mplib, "__version__", "?"), "planner": hasattr(mplib, "Planner"), "pass": hasattr(mplib, "Planner")}
    # Informational (beyond "mplib imports"): build a Planner for ManiSkill's Panda in a subprocess. With numpy 2
    # this segfaulted (mplib 0.1.1's pybind11), which is why setup_ms3.sh pins numpy<2.
    import subprocess
    import sys

    code = (
        "import mplib, mani_skill, os, numpy as np;"
        "d = os.path.join(os.path.dirname(mani_skill.__file__), 'assets/robots/panda');"
        "p = mplib.Planner(urdf=d + '/panda_v2.urdf', srdf=d + '/panda_v2.srdf', move_group='panda_hand_tcp');"
        "print('PLANNER_OK', len(p.user_joint_names), np.__version__)"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    result["mplib"]["planner_constructs"] = "PLANNER_OK" in r.stdout
    result["mplib"]["planner_check_output"] = (r.stdout.strip().splitlines() or [""])[-1] or f"returncode {r.returncode}"
    # disk: about 100 GB free under DATA_ROOT
    import os
    import shutil

    du = shutil.disk_usage(os.environ["DATA_ROOT"])
    result["disk"] = {"path": os.environ["DATA_ROOT"], "free_gb": du.free / 1e9, "total_gb": du.total / 1e9,
                      "pass": du.free / 1e9 >= 100.0}
    result["gpu_after"] = __import__("datagen.utils.gpu", fromlist=["gpu_snapshot"]).gpu_snapshot()
    result["pass"] = bool(
        result["gpu_sim"]["pass"] and result["render_physx_cpu"]["pass"] and result["render_physx_cuda"]["pass"] and result["mplib"]["pass"]
        and result["disk"]["pass"]
    )
    (OUT / "toolchain.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ("gpu_before", "gpu_after")}, indent=1))
    print("toolchain", "PASS" if result["pass"] else "FAIL")


if __name__ == "__main__":
    main()
