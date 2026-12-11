"""Dummy policy servers for the runner's dry runs (datagen/armswap/check_runner.py).

They speak openpi's websocket protocol through openpi's own server class (openpi.serving.websocket_policy_server at
215abfb, the class every model server here uses) and bind 127.0.0.1 only. Run them with the openpi environment's
python:  $DATA_ROOT/envs/openpi/bin/python -m datagen.armswap.dummy_server --kind zero --form velocity --port 8010

Kinds (each returns a (15, 8) chunk, the shape of both models' outputs):
  zero    zero motion. velocity form: zeros (joint velocities 0, gripper 0 = open); position form: the request's
          joint_position repeated (absolute targets = the current joints), gripper 0.
  replay  the recorded actions of a scripted episode: the runner's <stem>_queries.json (key "chunk", (8, 8) per
          request), one chunk per request in order, padded to 15 rows by repeating the last row; after the last recorded
          chunk, zero motion.
Every response also carries request_sha256 = sha256 of msgpack_numpy.Packer().pack(request as received), so that the
client can check that the server received exactly the bytes it sent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging

import numpy as np

CHUNK_ROWS = 15
LOOPBACK = "127.0.0.1"


class DummyPolicy:
    def __init__(self, kind: str, form: str, replay: str | None = None):
        assert kind in ("zero", "replay") and form in ("velocity", "position")
        self.kind, self.form = kind, form
        self.chunks = []
        if kind == "replay":
            self.chunks = [np.asarray(q["chunk"], dtype=np.float64) for q in json.load(open(replay))]
        self.n = 0

    def _zero(self, obs: dict) -> np.ndarray:
        a = np.zeros((CHUNK_ROWS, 8))
        if self.form == "position":
            a[:, :7] = np.asarray(obs["observation/joint_position"], dtype=np.float64)[None]
        return a

    def infer(self, obs: dict) -> dict:
        from openpi_client import msgpack_numpy

        h = hashlib.sha256(msgpack_numpy.Packer().pack(obs)).hexdigest()
        if self.kind == "replay" and self.n < len(self.chunks):
            c = self.chunks[self.n]
            a = np.concatenate([c, np.repeat(c[-1:], CHUNK_ROWS - len(c), axis=0)], axis=0)
        else:
            a = self._zero(obs)
        self.n += 1
        return {"actions": a, "request_sha256": h, "request_index": self.n - 1}


def main() -> None:
    from openpi.serving import websocket_policy_server

    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["zero", "replay"])
    ap.add_argument("--form", required=True, choices=["velocity", "position"])
    ap.add_argument("--replay", default=None, help="runner <stem>_queries.json of the scripted episode (kind replay)")
    ap.add_argument("--port", type=int, required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    policy = DummyPolicy(args.kind, args.form, args.replay)
    server = websocket_policy_server.WebsocketPolicyServer(policy, host=LOOPBACK, port=args.port,
                                                           metadata={"dummy": args.kind, "form": args.form})
    server.serve_forever()


if __name__ == "__main__":
    main()
