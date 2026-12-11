#!/usr/bin/env bash
# Upstream openpi policy server for pi05_droid_jointpos_polaris. Same env and loopback launcher as pi05_droid
# ($DATA_ROOT/envs/openpi, openpi@215abfb; loopback_serve.py binds 127.0.0.1 only). Config pi05_droid_jointpos_polaris (src/openpi/training/misc/polaris_config.py); checkpoint
# gs://openpi-assets/checkpoints/polaris/pi05_droid_jointpos_polaris, pre-fetched into
# $OPENPI_DATA_HOME/openpi-assets/checkpoints/polaris/pi05_droid_jointpos_polaris by bridge/scripts/fetch_gcs_public.py
# JAX: XLA_PYTHON_CLIENT_PREALLOCATE=false (env.sh).
# Usage: bash bridge/policies/servers/serve_pi05_droid_jointpos_polaris.sh [port=8004] [--host 127.0.0.1] [--allow-non-loopback]
set -euo pipefail
source "$(dirname "$0")/../../../env.sh"
PORT=${1:-8004}
shift || true
cd "$DATA_ROOT/third_party/openpi"
exec taskset -c "$BRIDGE_CPUS" "$DATA_ROOT/envs/openpi/bin/python" \
  "$PROJECT_ROOT/bridge/policies/servers/loopback_serve.py" \
  --upstream-script "$DATA_ROOT/third_party/openpi/scripts/serve_policy.py" "$@" -- \
  --port "$PORT" policy:checkpoint --policy.config=pi05_droid_jointpos_polaris \
  --policy.dir="$OPENPI_DATA_HOME/openpi-assets/checkpoints/polaris/pi05_droid_jointpos_polaris"
