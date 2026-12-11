#!/usr/bin/env bash
# Fetches the public policy checkpoints and the data samples over HTTPS (no credentials) and converts them:
#   - pi05_droid and pi05_droid_jointpos_polaris (Google Cloud Storage; every object checked against the MD5 checksum
#     that the service stores), about 12.4 GB each;
#   - droid_100 (Google Cloud Storage, checked the same way), about 2.2 GB, converted to one .npz per episode;
#   - LAP-3B (Hugging Face, revision 601db9c), about 12.4 GB; the SHA-256 of its normalisation statistics is checked;
#   - openvla-7b (Hugging Face, revision 47a0ec7), 15.1 GB; every file checked against the hub's hashes;
#   - a BridgeData V2 sample (validation shards 0-2 of bridge_dataset 1.0.0, 161 episodes, 376 MB), extracted with
#     openvla's own labels in the openvla environment.
# Run after setup/setup_model_envs.sh and setup/setup_openvla_env.sh, from the repository root:
#   bash setup/fetch_models_and_data.sh
# openvla-7b and the BridgeData V2 sample are fetched into new, empty directories; a directory that already holds the
# fetch's manifest.json (or the extraction's index.json) is left as it is.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
cd "$PROJECT_ROOT"
PY="$DATA_ROOT/envs/bridge/bin/python"
CK="$OPENPI_DATA_HOME/openpi-assets/checkpoints"
"$PY" bridge/scripts/fetch_gcs_public.py gs://openpi-assets/checkpoints/pi05_droid "$CK/pi05_droid"
"$PY" bridge/scripts/fetch_gcs_public.py gs://openpi-assets/checkpoints/polaris/pi05_droid_jointpos_polaris \
  "$CK/polaris/pi05_droid_jointpos_polaris"
"$PY" bridge/scripts/fetch_gcs_public.py gs://gresearch/robotics/droid_100 "$DATA_ROOT/datasets/droid_100"
"$DATA_ROOT/envs/droid_data/bin/python" bridge/scripts/convert_droid_rlds.py --rlds "$DATA_ROOT/datasets/droid_100/1.0.0" \
  --out "$DATA_ROOT/datasets/droid_100_npz"

LAP="$DATA_ROOT/checkpoints/lap/LAP-3B"
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('lihzha/LAP-3B', \
revision='601db9c1ab4bcaf6dddb160c7b2dec589a67b730', local_dir='$LAP')"
echo "884b957c85bcf5458995f6385904852616c815a4df56f0141b6bb853e68052de  $LAP/assets/lap/norm_stats.json" | sha256sum -c -

OV="$DATA_ROOT/checkpoints/openvla_7b/47a0ec7fc4ec123775a391911046cf33cf9ed83f"
[ -f "$OV/manifest.json" ] || "$PY" -I bridge/scripts/fetch_openvla_7b.py

BS="$DATA_ROOT/datasets/bridge_v2_sample"
[ -f "$BS/manifest.json" ] || "$PY" -I bridge/scripts/fetch_bridge_v2_sample.py --out "$BS" --shards 3
EP="$DATA_ROOT/eval/openvla_bridge/episodes"
[ -f "$EP/index.json" ] || CUDA_VISIBLE_DEVICES= "$DATA_ROOT/envs/openvla/bin/python" -I bridge/scripts/bridge_v2_extract.py \
  --data "$BS" --out "$EP"
