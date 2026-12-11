"""GPU helpers: check free GPU memory with nvidia-smi before a GPU job.

``require_gpu_memory(job_gb)`` refuses (raises) when the job, plus a 2 GB margin, does not fit in the
memory currently free on GPU 0. It also writes the nvidia-smi snapshot into the job's log.
"""

from __future__ import annotations

import subprocess

MARGIN_GB = 2.0


def gpu_snapshot(index: int = 0) -> dict:
    q = subprocess.run(
        [
            "nvidia-smi",
            f"--id={index}",
            "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    name, total, used, free, util = [x.strip() for x in q.split(",")]
    apps = subprocess.run(
        ["nvidia-smi", f"--id={index}", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    return {
        "name": name,
        "total_mib": int(total),
        "used_mib": int(used),
        "free_mib": int(free),
        "util_pct": int(util),
        "compute_apps": [a for a in apps.splitlines() if a.strip()],
    }


def require_gpu_memory(job_gb: float, index: int = 0, log=print) -> dict:
    snap = gpu_snapshot(index)
    need_mib = (job_gb + MARGIN_GB) * 1024
    log(f"[gpu] GPU {index} {snap['name']}: free {snap['free_mib']} MiB, job {job_gb} GB + {MARGIN_GB} GB margin; apps {snap['compute_apps']}")
    if snap["free_mib"] < need_mib:
        raise RuntimeError(
            f"GPU memory: job needs {job_gb} GB + {MARGIN_GB} GB margin = {need_mib:.0f} MiB but only {snap['free_mib']} MiB are free"
        )
    return snap
