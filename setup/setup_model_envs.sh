#!/usr/bin/env bash
# Builds the Python environments of the bridge and of the policy servers under $DATA_ROOT/envs. Run from the
# repository root:  bash setup/setup_model_envs.sh
#   bridge      the code and tests of bridge/ (Python 3.12)
#   openpi      the pi05_droid and pi05_droid_jointpos_polaris servers: openpi at commit 215abfb, installed exactly
#               from its own lock file (uv sync --frozen)
#   droid_data  reads the droid_100 RLDS sample (bridge/scripts/convert_droid_rlds.py)
#   lap         the LAP-3B server and bridge/scripts/lap_label_parity.py: lap at commit 3958d14, resolved by uv from
#               its pyproject.toml (LAP ships no lock file; uv writes an untracked uv.lock into the clone, which LAP's
#               .gitignore lists), then the version fixes listed below
# The openvla environment is built by setup/setup_openvla_env.sh.
# Third-party trees are cloned under $DATA_ROOT/third_party at pinned commits and are not edited.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
TP=$DATA_ROOT/third_party
mkdir -p "$TP" "$DATA_ROOT/envs"

# 1. bridge env
uv venv -q "$DATA_ROOT/envs/bridge" --python 3.12
uv pip install --python "$DATA_ROOT/envs/bridge/bin/python" "numpy==1.26.4" "scipy==1.17.1" "matplotlib==3.11.2" \
  "pyyaml==6.0.4" "pytest==9.2.0" "xacro==2.2.0" "opencv-python-headless==4.11.0.86" "pillow==13.0.0" \
  "msgpack==1.2.4" "websockets==17.4" "dm-tree==0.1.10" "huggingface_hub==2.6.0" "h5py==3.16.0" \
  "openpi-client @ git+https://github.com/Physical-Intelligence/openpi@215abfb217dbac7d5f1273282331b9b1866c0479#subdirectory=packages/openpi-client"

# 2. openpi env, exactly the upstream lock
if [ ! -d "$TP/openpi/.git" ]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Physical-Intelligence/openpi.git "$TP/openpi"
fi
git -C "$TP/openpi" checkout -q 215abfb217dbac7d5f1273282331b9b1866c0479
(cd "$TP/openpi" && GIT_LFS_SKIP_SMUDGE=1 UV_PROJECT_ENVIRONMENT="$DATA_ROOT/envs/openpi" \
  uv sync --frozen --python 3.11 --group rlds)
# The rlds group installs both tensorflow and tensorflow-cpu 2.15.0, so `import tensorflow` fails in this env. The
# servers do not import tensorflow; the env is left exactly as locked.

# 3. droid_data env (the TF/TFDS versions of openpi's rlds group)
uv venv -q "$DATA_ROOT/envs/droid_data" --python 3.11
uv pip install --python "$DATA_ROOT/envs/droid_data/bin/python" "tensorflow-cpu==2.15.0" "tensorflow-datasets==4.9.9" \
  "tensorflow-metadata==1.15.0" "numpy==1.26.4" "pillow==13.0.0"

# 4. lap env (LAP-3B server); the openpi submodule is the commit that lap@3958d14 pins (3e0325a)
if [ ! -d "$TP/lap/.git" ]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/lihzha/lap.git "$TP/lap"
fi
git -C "$TP/lap" checkout -q 3958d1466d5b92445b67de7d4202c19608ad4d56
(cd "$TP/lap" && git submodule update --init third_party/openpi && \
  GIT_LFS_SKIP_SMUDGE=1 UV_PROJECT_ENVIRONMENT="$DATA_ROOT/envs/lap" uv sync --python 3.11 --group cuda)
P=$DATA_ROOT/envs/lap/bin/python
# Fixes that make the resolved environment import (no source edits):
#  a) tensorflow and tensorflow-cpu 2.15.0 are both installed and overwrite each other's files: reinstall the
#     tensorflow-cpu files LAP asks for;
#  b) tensorflow-metadata 1.21 needs protobuf>=5 (TF 2.15 pins protobuf<5): 1.15.0;
#  c) pyarrow 26 / pandas 3 need numpy>=2 (LAP pins numpy<2): the versions of openpi's lock;
#  d) LAP's override ml-dtypes==0.4.1 (needed by jax 0.5.3);  e) pandas 2.2.3 needs pytz.
uv pip install --python "$P" --no-deps --reinstall-package tensorflow-cpu "tensorflow-cpu==2.15.0"
uv pip install --python "$P" --no-deps "ml-dtypes==0.4.1" "pyarrow==20.0.0" "pandas==2.2.3" \
  "tensorflow-metadata==1.15.0" "pytz==2025.2"
