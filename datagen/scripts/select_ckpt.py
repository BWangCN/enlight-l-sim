#!/usr/bin/env python3
"""Which PPO checkpoint is evaluated.

datagen/rl/ppo.py evaluates the deterministic policy every eval_freq iterations, before that iteration's update,
prints `eval_success_once_mean=<x>` and then saves that same policy (`model saved to runs/<run>/ckpt_<it>.pt`).
This script reads a run's log, pairs each evaluation with the checkpoint saved right after it, and prints the
checkpoint with the highest evaluation success_once (the later one on ties). final_ckpt.pt has no such evaluation
and is never a candidate. Every pair is printed to stderr; the chosen path alone to stdout.

Usage: source env.sh && $DG_PY datagen/scripts/select_ckpt.py $DG_LOGS/ppo/ppo_<run>.log
"""

from __future__ import annotations

import argparse
import re
import sys


def pairs(log_text: str) -> list[tuple[int, float, str]]:
    """(global step, evaluation success_once, checkpoint path) for every evaluated and saved policy, in log order."""
    out, step, val = [], None, None
    for line in log_text.splitlines():
        m = re.match(r"Epoch: (\d+), global_step=(\d+)", line)
        if m:
            step, val = int(m.group(2)), None
            continue
        m = re.match(r"eval_success_once_mean=([0-9.eE+-]+)", line)
        if m:
            val = float(m.group(1))
            continue
        m = re.match(r"model saved to (\S+/ckpt_\d+\.pt)", line)
        if m and val is not None:
            out.append((step, val, m.group(1)))
            val = None
    return out


def select(ps: list[tuple[int, float, str]]) -> tuple[int, float, str]:
    best = max(v for _, v, _ in ps)
    return [p for p in ps if p[1] == best][-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    args = ap.parse_args()
    with open(args.log, errors="replace") as f:
        ps = pairs(f.read())
    if not ps:
        sys.exit("no evaluated checkpoint in the log")
    for step, v, path in ps:
        print(f"{step / 1e6:6.2f}M  eval success_once {v:.4f}  {path}", file=sys.stderr)
    step, v, path = select(ps)
    print(f"chosen: {path} ({v:.4f} at {step / 1e6:.2f}M; highest, later on ties)", file=sys.stderr)
    print(path)


if __name__ == "__main__":
    main()
