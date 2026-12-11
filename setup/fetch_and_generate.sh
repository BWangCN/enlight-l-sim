#!/usr/bin/env bash
# Fetches the third-party description and assets at pinned versions and generates the robot assets.
# Run after setup/setup_sim_env.sh, from the repository root:  bash setup/fetch_and_generate.sh
#   1. flexiv_description (Enlight L and Grav description, Apache-2.0) at commit 4345ffd -> $DATA_ROOT/third_party
#   2. ManiSkill assets: the YCB objects and the Robotiq 2F-85 gripper -> $MS_ASSET_DIR
#   3. bridge/assets/enlight_l.urdf and enlight_l_grav.urdf (kinematics of the bridge), $DG_ASSETS/enlight_l_grav/
#      (the simulated Enlight L + Grav) and $DG_ASSETS/panda_robotiq_droid/ (the simulated DROID robot)
set -euo pipefail
source "$(dirname "$0")/../env.sh"
cd "$PROJECT_ROOT"
FD="$DATA_ROOT/third_party/flexiv_description"
if [ ! -d "$FD/.git" ]; then
  git clone https://github.com/flexivrobotics/flexiv_description.git "$FD"
fi
git -C "$FD" checkout -q 4345ffdffafdd09444564be620d6a577abf906f8
"$DG_PY" -m mani_skill.utils.download_asset ycb -y
"$DG_PY" -m mani_skill.utils.download_asset robotiq_2f -y
"$DG_PY" bridge/scripts/make_enlight_urdf.py --src "$FD"
"$DG_PY" datagen/scripts/make_enlight_assets.py --src "$FD"
"$DG_PY" -m datagen.armswap.make_franka_robotiq
