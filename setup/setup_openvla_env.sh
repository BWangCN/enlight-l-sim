#!/usr/bin/env bash
# Builds the openvla environment under $DATA_ROOT/envs/openvla, for openvla@c8f03f4 (cloned to
# $DATA_ROOT/third_party/openvla, not edited; used through PYTHONPATH) and the checkpoint openvla/openvla-7b.
#  - openvla's pyproject pins torch 2.2.0, which has no kernels for the GPU of the machine used. The inference
#    requirements of requirements-min.txt are kept (transformers==4.40.1, tokenizers==0.19.1, timm==0.9.10,
#    torch>=2.2.0) with torch 2.9.1 from PyPI (CUDA 12.8), the version of the simulation environment
#    (setup/setup_sim_env.sh).
#  - The reference's label and image code uses TensorFlow ops (relabel_bridge_actions, binarize_gripper_actions,
#    tf.image.resize lanczos3 in the BridgeData V2 client): tensorflow 2.15.0 and tensorflow-datasets 4.9.3 as openvla
#    pins them (and tensorflow-graphics 2021.12.3, which openvla's oxe/utils/droid_utils.py imports), as
#    tensorflow-cpu so that TensorFlow does not allocate GPU memory; dlimp from openvla's fork at commit 040105d.
#  - tensorflow-metadata 1.15.0: newer releases need protobuf>=5, which TensorFlow 2.15 does not allow (as in the
#    LAP environment, setup/setup_model_envs.sh).
#  - rich, einops and jsonlines are openvla's own dependencies (pyproject.toml) that its prismatic package imports.
#  - flash-attn is not installed: the server loads the model with PyTorch SDPA attention instead of openvla's
#    flash_attention_2 (bridge/policies/servers/loopback_openvla.py).
# Run from the repository root:  bash setup/setup_openvla_env.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
TP=$DATA_ROOT/third_party
mkdir -p "$TP" "$DATA_ROOT/envs"
if [ ! -d "$TP/openvla/.git" ]; then
  git clone https://github.com/openvla/openvla.git "$TP/openvla"
fi
git -C "$TP/openvla" checkout -q c8f03f48af692657d3060c19588038c7220e9af9
E=$DATA_ROOT/envs/openvla
uv venv -q "$E" --python 3.10
uv pip install --python "$E/bin/python" "torch==2.9.1" "torchvision==0.24.1" "transformers==4.40.1" \
  "tokenizers==0.19.1" "timm==0.9.10" "sentencepiece==0.1.99" "accelerate==1.15.0" "draccus==0.8.0" \
  "json-numpy==2.1.1" "fastapi==0.162.5" "uvicorn==0.54.0" "requests==2.34.2" "rich==15.0.0" "einops==0.8.2" \
  "jsonlines==4.0.0" "tensorflow-cpu==2.15.0" "tensorflow-datasets==4.9.3" "tensorflow-metadata==1.15.0" \
  "tensorflow-graphics==2021.12.3" "numpy==1.26.4" "pillow==12.3.0" "pytest==9.2.0" \
  "dlimp @ git+https://github.com/moojink/dlimp_openvla@040105d256bd28866cc6620621a3d5f7b6b91b46"
"$E/bin/python" -m pip --version >/dev/null 2>&1 || true
"$E/bin/python" - <<'PYEOF'
import importlib.metadata as md
for p in ("torch", "torchvision", "transformers", "tokenizers", "timm", "tensorflow-cpu", "tensorflow-datasets", "dlimp", "numpy"):
    print(p, md.version(p))
PYEOF
