#!/usr/bin/env bash
# Builds the simulation environment $DG/envs/ms3 (Python 3.11). Run from the repository root:
#   bash setup/setup_sim_env.sh
# Python 3.11: mplib 0.1.1 (pinned by ManiSkill 3.0.1) has wheels for cp37-cp312; sapien 3.0.3 for cp310-cp314.
# ManiSkill is installed (non-editable) from a checkout of haosulab/ManiSkill at 62ff3a5 (v3.0.1-9-g62ff3a5, package
# version 3.0.1). torch 2.9.1 from PyPI is built with CUDA 12.8.
# numpy < 2: mplib 0.1.1 was built with a pybind11 that segfaults under numpy 2 (Planner() crashes in
# ArticulatedModel); opencv-python < 4.12 because 4.12+ requires numpy >= 2.
# setup/sim_constraints.txt pins every other package to the version of the environment in which the code was run.
# The closed-loop runner (datagen/armswap/runner.py) talks to the policy servers with openpi's own client package,
# installed from openpi at commit 215abfb.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
mkdir -p "$DG/third_party" "$DG/envs"
if [ ! -d "$DG/third_party/ManiSkill/.git" ]; then
  git clone https://github.com/haosulab/ManiSkill.git "$DG/third_party/ManiSkill"
fi
git -C "$DG/third_party/ManiSkill" checkout -q 62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3
uv venv --python 3.11 "$DG/envs/ms3"
taskset -c "$DATAGEN_CPUS" uv pip install --python "$DG/envs/ms3/bin/python" -c "$PROJECT_ROOT/setup/sim_constraints.txt" \
  "torch==2.9.1" "torchvision==0.24.1" "$DG/third_party/ManiSkill" tensorboard diffusers pytest matplotlib xacro \
  "opencv-python<4.12" "numpy<2" \
  "openpi-client @ git+https://github.com/Physical-Intelligence/openpi@215abfb217dbac7d5f1273282331b9b1866c0479#subdirectory=packages/openpi-client"
uv pip freeze --python "$DG/envs/ms3/bin/python" > "$DG/envs/ms3.freeze.txt"
