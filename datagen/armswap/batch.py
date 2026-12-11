"""Batch driver of the arm-swap runner.

    python -m datagen.armswap.batch --model pi05_droid --tasks bowl,drawer --conds A,B_threshold,C_threshold \
        --seeds 30000000:30000010 --workers 4 [--port 8000]

Episodes run in parallel worker processes (spawned; one episode = one environment); with a model, all workers query
the same server (openpi's server answers one request at a time). An episode whose result file exists is skipped, so a
stopped run resumes. Results: $DATA_ROOT/eval/armswap/runs/<model>/<task>/<condition>[_<sync>]/seed<seed>.{json,npz,_steps.json,
_queries.json} (runner.py). Progress and failures: one JSON line per episode on stdout.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import pathlib
import time
import traceback

RUNS = pathlib.Path(os.environ.get("DATA_ROOT", "")) / "eval" / "armswap" / "runs"


CONNECT_TRIES = 5
CONNECT_WAIT_S = 30.0


def episode_path(model: str, task: str, cond: str, sync: str, seed: int, root: pathlib.Path = RUNS) -> pathlib.Path:
    sub = cond if cond == "A" else f"{cond}_{sync}"
    return root / model / task / sub / f"seed{seed}.json"


def _work(args: tuple) -> dict:
    model, task, cond, sync, seed, port, root, store_images = args
    import torch

    torch.set_num_threads(1)
    from datagen.armswap import runner as R

    t0 = time.time()
    try:
        # A server that is still compiling its first inference can let the websocket handshake time out. The
        # connection is made before the episode starts, so such a job is
        # simply tried again, up to CONNECT_TRIES times, CONNECT_WAIT_S apart.
        for attempt in range(CONNECT_TRIES):
            try:
                res = R.run_episode(R.EpisodeSpec(task, cond, model, seed, sync=sync, port=port, store_images=store_images),
                                    pathlib.Path(root))
                break
            except (TimeoutError, ConnectionError) as e:
                if attempt == CONNECT_TRIES - 1 or "handshake" not in str(e) and not isinstance(e, ConnectionRefusedError):
                    raise
                time.sleep(CONNECT_WAIT_S)
        return {"model": model, "task": task, "cond": cond, "sync": sync, "seed": seed, "ok": True,
                "success": res["success"], "min_tool_to_target_m": round(res["min_tool_to_target_m"], 4),
                "wall_s": round(time.time() - t0, 1)}
    except Exception as e:  # noqa: BLE001 - recorded and reported, the batch goes on
        return {"model": model, "task": task, "cond": cond, "sync": sync, "seed": seed, "ok": False,
                "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-3000:]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", default="bowl,drawer")
    ap.add_argument("--conds", required=True, help="comma list of A, B_threshold, B_replan, C_threshold, C_replan")
    ap.add_argument("--seeds", required=True, help="first:last (exclusive)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--root", default=str(RUNS))
    ap.add_argument("--no-images", action="store_true", help="do not store the 224 x 224 request images (hashes only)")
    args = ap.parse_args()
    a, b = (int(x) for x in args.seeds.split(":"))
    root = pathlib.Path(args.root)
    jobs = []
    for task in args.tasks.split(","):
        for c in args.conds.split(","):
            cond, sync = (c.split("_") + ["threshold"])[:2]
            for seed in range(a, b):
                if episode_path(args.model, task, cond, sync, seed, root).exists():
                    continue
                jobs.append((args.model, task, cond, sync, seed, args.port, str(root), not args.no_images))
    # seed-major order: the first seeds of every task and condition finish first (pages are filled in seed order)
    jobs.sort(key=lambda j: (j[4], j[1], j[2], j[3]))
    print(json.dumps({"start": time.strftime("%H:%M:%S"), "jobs": len(jobs), "workers": args.workers}), flush=True)
    with cf.ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
        for f in cf.as_completed([ex.submit(_work, j) for j in jobs]):
            print(json.dumps(f.result()), flush=True)
    print(json.dumps({"end": time.strftime("%H:%M:%S")}), flush=True)


if __name__ == "__main__":
    main()
