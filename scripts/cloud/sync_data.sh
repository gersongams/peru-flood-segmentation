#!/usr/bin/env bash
# Run ON the Mac. Copies the repo (as a git bundle of main, or of $REF) and the Peru data to a pod.
#   scripts/cloud/sync_data.sh <host> <port>     # from the pod's SSH block (public IP + port)
#   SYNC_S1F11=1 scripts/cloud/sync_data.sh ...  # also copy Sen1Floods11 S2Hand + LabelHand + splits
#   SYNC_PERU=0 SYNC_S1F11=1 ...                 # Sen1Floods11 only (source-model runs)
set -euo pipefail
HOST=${1:?usage: sync_data.sh <host> <port>}
PORT=${2:?usage: sync_data.sh <host> <port>}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
SSH="ssh -p $PORT -i ${SSH_KEY:-$HOME/.ssh/id_ed25519_runpod} -o StrictHostKeyChecking=accept-new"

cd "$REPO"
B=$(mktemp -d)/repo.bundle
git bundle create "$B" "${REF:-main}"
rsync -rltz -e "$SSH" "$B" scripts/cloud/setup_pod.sh "root@$HOST:/workspace/"
# Only what the Peru runs read; data/ keeps the repo layout so the configs work unchanged.
#   PERU_DEST=/workspace/data_peru_v1 ...         # sprint 13: keep Peru v1 on the volume, outside the repo
#                                                 # (scripts/cloud/prepare_pod_data.sh builds the local copy)
if [ "${SYNC_PERU:-1}" = 1 ]; then
  DEST=${PERU_DEST:-/workspace/peru-flood-segmentation/data/peru}
  $SSH "root@$HOST" mkdir -p "$DEST"
  rsync -rltz --stats -e "$SSH" data/peru/unosat2023 data/peru/emsr2017 "root@$HOST:$DEST/"
fi
if [ "${SYNC_S1F11:-0}" = 1 ]; then
  D=data/sen1floods11/v1.1
  $SSH "root@$HOST" mkdir -p /workspace/peru-flood-segmentation/$D/data/flood_events/HandLabeled
  rsync -rltz --stats -e "$SSH" $D/data/flood_events/HandLabeled/S2Hand $D/data/flood_events/HandLabeled/LabelHand \
    "root@$HOST:/workspace/peru-flood-segmentation/$D/data/flood_events/HandLabeled/"
  rsync -rltz -e "$SSH" $D/splits "root@$HOST:/workspace/peru-flood-segmentation/$D/"
fi
