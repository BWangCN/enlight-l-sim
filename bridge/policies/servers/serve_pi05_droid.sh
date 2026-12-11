#!/usr/bin/env bash
# Upstream openpi policy server for pi05_droid. Own env: $DATA_ROOT/envs/openpi (uv sync --frozen of openpi@215abfb,
# setup/setup_model_envs.sh). Checkpoint gs://openpi-assets/checkpoints/pi05_droid, pre-fetched (md5-verified) into
# $OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_droid by bridge/scripts/fetch_gcs_public.py.
# Binds 127.0.0.1 only through loopback_serve.py, which wraps the upstream scripts/serve_policy.py (it binds all
# interfaces) without editing it.
# Usage: bash bridge/policies/servers/serve_pi05_droid.sh [port=8001] [--host 127.0.0.1] [--allow-non-loopback]
set -euo pipefail
source "$(dirname "$0")/../../../env.sh"
PORT=${1:-8001}
shift || true
cd "$DATA_ROOT/third_party/openpi"
exec taskset -c "$BRIDGE_CPUS" "$DATA_ROOT/envs/openpi/bin/python" \
  "$PROJECT_ROOT/bridge/policies/servers/loopback_serve.py" \
  --upstream-script "$DATA_ROOT/third_party/openpi/scripts/serve_policy.py" "$@" -- \
  --port "$PORT" policy:checkpoint --policy.config=pi05_droid \
  --policy.dir="$OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_droid"
