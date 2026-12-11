#!/usr/bin/env bash
# openvla REST policy server for openvla/openvla-7b. Environment: $DATA_ROOT/envs/openvla
# (setup/setup_openvla_env.sh), openvla@c8f03f4 in $DATA_ROOT/third_party/openvla. Checkpoint openvla/openvla-7b @
# 47a0ec7fc4ec123775a391911046cf33cf9ed83f in $DATA_ROOT/checkpoints/openvla_7b/<revision>
# (bridge/scripts/fetch_openvla_7b.py). Binds 127.0.0.1 only through loopback_openvla.py, which wraps the upstream
# vla-scripts/deploy.py (it binds all interfaces by default) without editing it.
# In bf16 the weights alone take 15.1 GB of GPU memory (the three safetensors files of the checkpoint).
# Usage: bash bridge/policies/servers/serve_openvla_7b.sh [port=8003] [--host 127.0.0.1] [--allow-non-loopback]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../../../env.sh"
PORT=${1:-8003}
shift || true
CKPT="$DATA_ROOT/checkpoints/openvla_7b/47a0ec7fc4ec123775a391911046cf33cf9ed83f"
export OPENVLA_SRC="$DATA_ROOT/third_party/openvla"
exec taskset -c "$BRIDGE_CPUS" "$DATA_ROOT/envs/openvla/bin/python" "$PROJECT_ROOT/bridge/policies/servers/loopback_openvla.py" \
  --checkpoint "$CKPT" --port "$PORT" "$@"
