#!/usr/bin/env bash
# Fetches, each at its pinned commit and without history, the repositories that docs/LABELS.md cites and that the other
# setup scripts do not fetch: DROID, bridge_data_robot and the two Interbotix repositories, into $DATA_ROOT/third_party.
# bridge/scripts/labels_citations.py --check reads them, and bridge/tests/test_openvla_wrapper.py compares the WidowX
# Euler conventions of bridge/policies/openvla_7b.py with bridge_data_robot's. Nothing in them is installed or run.
# Run from the repository root:  bash setup/fetch_cited_sources.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
TP=$DATA_ROOT/third_party
fetch() {  # fetch <directory under third_party> <url> <commit>
  local d="$TP/$1"
  if [ "$(git -C "$d" rev-parse HEAD 2>/dev/null)" = "$3" ]; then return 0; fi
  mkdir -p "$d"
  git -C "$d" init -q
  git -C "$d" remote get-url origin >/dev/null 2>&1 || git -C "$d" remote add origin "$2"
  git -C "$d" fetch -q --depth 1 origin "$3"
  git -C "$d" checkout -q FETCH_HEAD
}
fetch droid https://github.com/droid-dataset/droid.git 33ae6a67274f36d2e29525b86f23a56616ef43a7
fetch bridge_data_robot https://github.com/rail-berkeley/bridge_data_robot.git b841131ecd512bafb303075bd8f8b677e0bf9f1f
fetch interbotix/interbotix_ros_manipulators https://github.com/Interbotix/interbotix_ros_manipulators.git \
  834edcbe6b955497d10ebc20ea9242c3f61e8fd1
fetch interbotix/interbotix_ros_toolboxes https://github.com/Interbotix/interbotix_ros_toolboxes.git \
  af96d28bcdf23fccd94a922bd23fb74f8156d914
