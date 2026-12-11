# Source this file before running anything in this repository:  source env.sh
# It sets the locations that the code and the scripts read. DATA_ROOT holds everything that is not part of the
# repository: Python environments, third-party checkouts, downloaded and generated assets, checkpoints, recordings,
# datasets and logs. Default: data/ inside the repository (ignored by git); set DATA_ROOT before sourcing to use
# another disk.
_ENV_SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_ROOT="$_ENV_SH_DIR"
export DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"
export DG="$DATA_ROOT/datagen"
export DG_PY="${DG_PY:-$DG/envs/ms3/bin/python}"        # simulation environment (setup/setup_sim_env.sh)
export MS_ASSET_DIR="${MS_ASSET_DIR:-$DG/ms_assets}"     # ManiSkill downloads (YCB objects, Robotiq 2F-85)
export MS_SKIP_ASSET_DOWNLOAD_PROMPT=1
export DG_ASSETS="$DG/assets"                            # generated robot assets (setup/fetch_and_generate.sh)
export DG_LOGS="$DG/logs" DG_RUNS="$DG/runs" DG_TRAJ="$DG/trajectories" DG_DATASETS="$DG/datasets"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$DATA_ROOT/checkpoints/openpi}"   # policy checkpoints
export WANDB_MODE=disabled
export XLA_PYTHON_CLIENT_PREALLOCATE=false               # the JAX policy servers allocate GPU memory as needed
export DATAGEN_CPUS="${DATAGEN_CPUS:-0-$(( $(nproc) - 1 ))}"   # CPU list for taskset; default: all CPUs
export BRIDGE_CPUS="${BRIDGE_CPUS:-$DATAGEN_CPUS}"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
mkdir -p "$MS_ASSET_DIR" "$DG_ASSETS" "$DG_LOGS" "$DG_RUNS" "$DG_TRAJ" "$DG_DATASETS"
