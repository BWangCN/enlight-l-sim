#!/usr/bin/env bash
# Open-loop evaluation: both models on every language episode of droid_100 (stride 15), then the input-pipeline
# variants (one corrupted input each). Needs both servers (bridge/policies/servers/serve_pi05_droid.sh 8001,
# serve_lap.sh 8002) and the TF-decoded frames (bridge/scripts/decode_eval_frames.py).
# Results: $DATA_ROOT/eval/openloop/<model>/<variant>/.
set -euo pipefail
source "$(dirname "$0")/../../env.sh"
cd "$PROJECT_ROOT"
PY="taskset -c $BRIDGE_CPUS $DATA_ROOT/envs/bridge/bin/python"
VARIANTS=${VARIANTS:-"none wrist_flip bgr swap_cams ext2 wrong_prompt state_units"}
for v in $VARIANTS; do
  $PY -m bridge.policies.openloop_eval --model pi05_droid --port 8001 --variant "$v"
  $PY -m bridge.policies.openloop_eval --model lap_3b --port 8002 --variant "$v"
done
