#!/usr/bin/env bash
# Run ON the pod after setup_pod.sh (sprint 13). Rebuilds the fast local data copy from the copy of
# Peru v1 kept on the pod's volume, so a stopped and resumed pod (container disk wiped) needs no new
# upload. Steps: check the volume copy against the v1 record (scripts/freeze_peru.py --check),
# write the uncompressed working copy and the .npy cache on the container disk (both verified
# identical, scripts/cloud/decompress_chips.py and build_npy_cache.py), point data/peru at it.
#   bash scripts/cloud/prepare_pod_data.sh            # volume copy at /workspace/data_peru_v1
set -euo pipefail
ROOT=/workspace/peru-flood-segmentation
VOL=${VOL:-/workspace/data_peru_v1}
LOCAL=/root/data/peru_raw
cd "$ROOT"
[ -d "$VOL/unosat2023" ] || { echo "no Peru data at $VOL (upload it with scripts/cloud/sync_data.sh first)"; exit 1; }
mkdir -p data
ln -sfn "$VOL" data/peru
/root/venv/bin/python scripts/freeze_peru.py --check
if [ ! -f "$LOCAL/.ready" ]; then
  rm -rf "$LOCAL"
  OMP_NUM_THREADS=1 /root/venv/bin/python scripts/cloud/decompress_chips.py "$VOL" "$LOCAL" --workers "${WORKERS:-12}"
  OMP_NUM_THREADS=1 /root/venv/bin/python scripts/cloud/build_npy_cache.py "$LOCAL" --workers "${WORKERS:-12}"
  touch "$LOCAL/.ready"
fi
ln -sfn "$LOCAL" data/peru
echo "data/peru -> $(readlink data/peru)"
