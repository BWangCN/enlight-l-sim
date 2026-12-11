"""Dry runs of the closed-loop runner (datagen/armswap/runner.py) with dummy servers, and a byte-for-byte comparison of
its requests with those of openpi's DROID client.

(a) dry runs. Scripted episodes: the oracle (datagen/armswap/oracle.py) in condition A on development seed SEED, per
    task and action form; their recorded chunks feed the replay server. Dummy servers (datagen/armswap/dummy_server.py,
    openpi's websocket server on 127.0.0.1, one at a time): zero motion and replay, each in both action forms. Each
    runs through conditions A, B (sync threshold), B (sync replan), C (sync threshold) and C (sync replan), both
    tasks, EPISODE_STEPS steps, seed SEED. Pass: no exception, every step logged, and for every request the server's
    echoed hash of the message it received equals the hash of the message the runner sent.
(b) byte for byte. For the first request of an episode in each condition (B: swapped images; A and C: raw), the
    msgpack bytes (openpi_client.msgpack_numpy, the client's own packer) of the runner's request equal those of the
    request openpi's DROID client builds from the same camera frames and robot state (droid_client_request below, a
    replica of examples/droid/main.py at 215abfb, fed the camera frame as a ZED camera delivers it: BGRA).
Writes $DATA_ROOT/eval/armswap/check_runner.json; episode logs under $DATA_ROOT/eval/armswap/check_runner/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import socket
import subprocess
import sys
import time

import numpy as np

SEED = 42000000  # a development seed (not an EVAL_SEED)
PORT = 8010
ROOT = pathlib.Path(os.environ.get("DATA_ROOT", "")) / "eval" / "armswap"
OUT = ROOT / "check_runner.json"
REPO = pathlib.Path(__file__).resolve().parents[2]
RUNS = [("A", "threshold"), ("B", "threshold"), ("B", "replan"), ("C", "threshold"), ("C", "replan")]


def droid_client_request(ext_bgra: np.ndarray, wrist_bgra: np.ndarray, joint_positions: list, gripper_position: float,
                         instruction: str) -> dict:
    """openpi@215abfb examples/droid/main.py: _extract_observation (lines 196-240: drop alpha, BGR -> RGB,
    joint_position = np.array(robot_state["joint_positions"]), gripper_position =
    np.array([robot_state["gripper_position"]])) and the request (lines 119-127)."""
    from openpi_client import image_tools

    left_image = ext_bgra[..., :3][..., ::-1]
    wrist_image = wrist_bgra[..., :3][..., ::-1]
    joint_position = np.array(joint_positions)
    gripper = np.array([gripper_position])
    return {
        "observation/exterior_image_1_left": image_tools.resize_with_pad(left_image, 224, 224),
        "observation/wrist_image_left": image_tools.resize_with_pad(wrist_image, 224, 224),
        "observation/joint_position": joint_position,
        "observation/gripper_position": gripper,
        "prompt": instruction,
    }


def to_bgra(rgb: np.ndarray) -> np.ndarray:
    return np.concatenate([rgb[..., ::-1], np.full(rgb.shape[:2] + (1,), 255, np.uint8)], axis=-1)


def byte_check(task: str, condition: str, form: str) -> dict:
    from openpi_client import msgpack_numpy

    from datagen.armswap import runner as R

    R.quiet_envelope()
    ep = R.Episode(R.EpisodeSpec(task, condition, f"oracle_{form}", SEED, steps=0), ROOT / "check_runner" / "byte_check")
    req, _ = ep.observe()
    im = ep.last_raw_images
    ref = droid_client_request(to_bgra(im["exterior"]), to_bgra(im["wrist"]), ep.policy_joints().tolist(),
                               ep.gripper_position(), ep.prompt)
    a, b = msgpack_numpy.Packer().pack(req), msgpack_numpy.Packer().pack(ref)
    per_key = {k: bool(np.asarray(req[k]).dtype == np.asarray(ref[k]).dtype and np.asarray(req[k]).shape ==
                       np.asarray(ref[k]).shape and np.asarray(req[k]).tobytes() == np.asarray(ref[k]).tobytes())
               if k != "prompt" else req[k] == ref[k] for k in ref}
    ep.env.close()
    return {"task": task, "condition": condition, "form": form, "bytes_equal": a == b, "n_bytes": len(a),
            "sha256": hashlib.sha256(a).hexdigest(), "keys_in_order": list(req) == list(ref), "per_key_equal": per_key,
            "image_shapes": {k: list(np.asarray(req[k]).shape) for k in req if "image" in k},
            "raw_image_shape": list(im["exterior"].shape)}


def wait_port(port: int, timeout: float = 60.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError(f"dummy server on port {port} did not come up")


def start_server(kind: str, form: str, replay: pathlib.Path | None, log: pathlib.Path) -> subprocess.Popen:
    py = pathlib.Path(os.environ["DATA_ROOT"]) / "envs" / "openpi" / "bin" / "python"
    cmd = [str(py), "-m", "datagen.armswap.dummy_server", "--kind", kind, "--form", form, "--port", str(PORT)]
    if replay is not None:
        cmd += ["--replay", str(replay)]
    env = dict(os.environ, PYTHONPATH=str(REPO))
    p = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env, cwd=str(REPO))
    wait_port(PORT)
    return p


def dry_runs() -> list[dict]:
    from datagen.armswap import runner as R

    R.quiet_envelope()
    rows = []
    logs = ROOT / "check_runner" / "server_logs"
    logs.mkdir(parents=True, exist_ok=True)
    scripted = {}
    for task in ("bowl", "drawer"):
        for form in ("velocity", "position"):
            r = R.run_episode(R.EpisodeSpec(task, "A", f"oracle_{form}", SEED, store_images=False), ROOT / "check_runner" / "scripted")
            stem = ROOT / "check_runner" / "scripted" / f"oracle_{form}" / task / "A" / f"seed{SEED}"
            scripted[(task, form)] = pathlib.Path(f"{stem}_queries.json")
            rows.append({"kind": "scripted_source", "task": task, "form": form, "condition": "A", "success": r["success"],
                         "queries": r["queries"]})
    for kind in ("zero", "replay"):
        for form in ("velocity", "position"):
            for task in ("bowl", "drawer"):
                for cond, sync in RUNS:
                    replay = scripted[(task, form)] if kind == "replay" else None
                    srv = start_server(kind, form, replay, logs / f"{kind}_{form}_{task}_{cond}_{sync}.log")
                    row = {"kind": kind, "form": form, "task": task, "condition": cond, "sync": sync}
                    try:
                        res = R.run_episode(R.EpisodeSpec(task, cond, f"dummy_{kind}", SEED, sync=sync, port=PORT, form=form),
                                            ROOT / "check_runner" / "dry")
                        model = f"dummy_{kind}_{form}"
                        sub = f"{cond}_{sync}" if cond != "A" else "A"
                        q = json.load(open(ROOT / "check_runner" / "dry" / model / task / sub / f"seed{SEED}_queries.json"))
                        row.update(ok=True, steps=res["steps"], queries=res["queries"],
                                   wire_checked=sum("wire_ok" in x for x in q), wire_ok=sum(bool(x.get("wire_ok")) for x in q),
                                   success=res["success"], min_tool_to_target_m=res["min_tool_to_target_m"],
                                   counts=res["counts"])
                    except Exception as e:  # noqa: BLE001 - the check records any failure
                        import traceback

                        row.update(ok=False, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-2000:])
                    finally:
                        srv.terminate()
                        srv.wait(timeout=30)
                    rows.append(row)
                    print(json.dumps({k: v for k, v in row.items() if k not in ("tb", "counts")}), flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["a", "b", "all"])
    args = ap.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res["seed"] = SEED
    if args.part in ("b", "all"):
        res["b"] = [byte_check(t, c, f) for t in ("bowl", "drawer") for c in ("A", "B", "C") for f in ("velocity",)]
        res["pass_b"] = all(r["bytes_equal"] for r in res["b"])
        print(json.dumps({"pass_b": res["pass_b"], "rows": [(r["task"], r["condition"], r["bytes_equal"], r["n_bytes"]) for r in res["b"]]}))
    if args.part in ("a", "all"):
        rows = dry_runs()
        runs = [r for r in rows if r["kind"] != "scripted_source"]
        res["a"] = rows
        res["pass_a"] = bool(runs) and all(r["ok"] and r["steps"] == 450 and r["wire_checked"] == r["queries"] and
                                           r["wire_ok"] == r["queries"] for r in runs)
        print(json.dumps({"pass_a": res["pass_a"], "n_runs": len(runs)}))
    if "pass_a" in res and "pass_b" in res:
        res["pass"] = res["pass_a"] and res["pass_b"]
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    sys.exit(main())
