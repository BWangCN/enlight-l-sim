#!/usr/bin/env bash
# Upstream LAP policy server for LAP-3B, equivalent to the README's
#   JAX_PLATFORMS=cuda uv run --group cuda scripts/serve_policy.py --env=LAP
# (EnvMode.LAP = Checkpoint(config="lap", dir="checkpoints/lap", type="flow")) with the checkpoint
# lihzha/LAP-3B@601db9c in $DATA_ROOT/checkpoints/lap/LAP-3B (setup/fetch_models_and_data.sh).
# Own env: $DATA_ROOT/envs/lap (lap@3958d14, setup/setup_model_envs.sh).
# Binds 127.0.0.1 only through loopback_serve.py, which wraps the upstream scripts/serve_policy.py (it binds all
# interfaces) without editing it.
# Usage: bash bridge/policies/servers/serve_lap.sh [port=8002] [--host 127.0.0.1] [--allow-non-loopback]
set -euo pipefail
source "$(dirname "$0")/../../../env.sh"
PORT=${1:-8002}
shift || true
cd "$DATA_ROOT/third_party/lap"
export JAX_PLATFORMS=cuda
exec taskset -c "$BRIDGE_CPUS" "$DATA_ROOT/envs/lap/bin/python" \
  "$PROJECT_ROOT/bridge/policies/servers/loopback_serve.py" \
  --upstream-script "$DATA_ROOT/third_party/lap/scripts/serve_policy.py" "$@" -- \
  --port "$PORT" policy:checkpoint --policy.config=lap --policy.dir="$DATA_ROOT/checkpoints/lap/LAP-3B" \
  --policy.type=flow
