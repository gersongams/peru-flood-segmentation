#!/usr/bin/env bash
# Run ON the pod with setsid/nohup. Sprint 13 (OpenSpec change sprint13-ablation-slicing): M4 and M2.
#   setsid nohup bash scripts/cloud/run_sprint13.sh "unet_indices:0 terramind_hires:0 ..." > /root/run_sprint13.log 2>&1 &
#   bash scripts/cloud/run_sprint13.sh "unet_indices:0 ref_unet:0 | ref_prithvi_eo_v2_300:0 ..."   # explicit lanes
#   RUN_NAME=sprint13_smoke bash scripts/cloud/run_sprint13.sh "unet_indices:0 terramind_hires:0 prithvi_hires:0" -- --trainer.max_epochs=2
# A run spec is <variant>:<seed>. Variants: unet_indices, terramind_hires, prithvi_hires (the
# ablations) and ref_unet, ref_terramind_v1_base, ref_prithvi_eo_v2_300 (reference configs, the
# fallback when the October logits are not available).
# Each run: fit (train peru-train, select peru-dev) → validate the best checkpoint with
# SaveValPredictions (dev logits) → scripts/slice_counts.py (checks count IoU = logged best IoU).
# Runs go to two lanes that train side by side on the GPU. Results are copied to the volume
# ($KEEP) after every run. At the end: $KEEP/ALL_DONE, then, with AUTO_STOP=1 (default), the pod
# stops itself after STOP_GRACE_MIN minutes (default 45) to leave time to fetch the results
# (M1 lesson: the pod stayed idle for hours).
set -uo pipefail
SPECS=${1:?run specs}; shift
[ "${1:-}" = "--" ] && shift
cd /workspace/peru-flood-segmentation
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR=/root/.cache/uv UV_PROJECT_ENVIRONMENT=/root/venv HF_HOME=/workspace/.cache/huggingface
# The pod's CPU quota (cgroup cpu.max, ~18 CPUs on pod fwi5wcjmn8ymwj) is far below the 128 cores
# nproc reports; libraries that start one thread per visible core then starve the GPU (smoke run,
# 2026-12-12: GPU at 0 %, one process at 2,300 % CPU). Cap the threads per process.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True} OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4} GDAL_NUM_THREADS=${GDAL_NUM_THREADS:-1}
# Data on the container disk, not on the network volume (/workspace is MooseFS on this pod).
[ -L data/peru ] || echo "warning: data/peru is not the local copy; reading from the network volume is slow"
NAME=${RUN_NAME:-sprint13}
LOCAL=/root/outputs/$NAME KEEP=/workspace/outputs/$NAME
mkdir -p "$LOCAL/logs" "$LOCAL/counts" "$KEEP"
# After a pod stop: bring back the queue record, logs and counts from the volume first, so the
# periodic sync to $KEEP extends them instead of overwriting them (run directories stay on the
# volume; an unfinished one is brought back by one_run).
[ -f "$KEEP/queue.txt" ] && rsync -rlt --exclude 'lightning_logs/' --exclude ALL_DONE "$KEEP/" "$LOCAL/"
rm -f "$KEEP/ALL_DONE"
PERU=(-c configs/datasets/peru_unosat.yaml -c configs/datasets/npy_cache.yaml -c configs/trainer/cuda.yaml)
# Data workers per training process. Loading is CPU-bound (~0.3-0.4 s per chip through TerraTorch's
# rioxarray path, measured on the pod); 2 lanes × 8 workers use the pod's ~18-CPU quota. A loader
# setting, not part of the experiment: variants and references use the same value.
NUM_WORKERS=${NUM_WORKERS:-8}

configs() {  # variant → config arguments
  case $1 in
    unet_indices)    echo "-c configs/unet.yaml ${PERU[*]} -c configs/variants/unet_indices.yaml" ;;
    terramind_hires) echo "-c configs/terramind_v1_base.yaml ${PERU[*]} -c configs/variants/terramind_hires.yaml" ;;
    prithvi_hires)   echo "-c configs/prithvi_eo_v2_300.yaml ${PERU[*]} -c configs/variants/prithvi_hires.yaml" ;;
    ref_*)           echo "-c configs/${1#ref_}.yaml ${PERU[*]}" ;;
    *) return 1 ;;
  esac
}

sync_keep() {  # container disk → volume. Run directories are mirrored one by one with --delete, so a
  # checkpoint replaced by a better epoch is also removed from the volume (on 2026-12-12 the stale
  # best-*.ckpt copies filled the 40 GB volume and later results were lost); runs that exist only on
  # the volume (earlier sessions) are not touched. Everything else (queue.txt, logs, counts) is copied.
  local d
  for d in "$LOCAL"/*/lightning_logs/*/; do
    [ -d "$d" ] || continue
    mkdir -p "$KEEP/${d#"$LOCAL"/}" && rsync -rlt --delete "$d" "$KEEP/${d#"$LOCAL"/}"
  done
  rsync -rlt --exclude 'lightning_logs/' "$LOCAL/" "$KEEP/"
  local free; free=$(df -Pk "$KEEP" | awk 'NR==2 {print $4}')
  [ "${free:-0}" -lt 5000000 ] && echo "WARNING: less than 5 GB free on the volume ($KEEP)" | tee -a "$LOCAL/queue.txt"
}

one_run() {  # variant seed [extra fit args]
  local v=$1 s=$2; shift 2
  local cfg; cfg=$(configs "$v") || { echo "unknown variant $v"; return 1; }
  local run=$LOCAL/$v/lightning_logs/seed$s log=$LOCAL/logs/${v}_seed$s.log
  [ -f "$KEEP/$v/lightning_logs/seed$s/done" ] && { echo "$v seed$s already done"; return 0; }
  # A pod stop wipes $LOCAL (container disk) but not $KEEP (volume, synced every 10 min): bring an
  # unfinished run back from the volume so it resumes from its last checkpoint.
  if [ ! -f "$run/checkpoints/last.ckpt" ] && [ -f "$KEEP/$v/lightning_logs/seed$s/checkpoints/last.ckpt" ]; then
    mkdir -p "$run" && rsync -rlt "$KEEP/$v/lightning_logs/seed$s/" "$run/"
    echo "$v seed$s resumed from the volume copy $(date -Is)" | tee -a "$LOCAL/queue.txt"
  fi
  local resume=(); [ -f "$run/checkpoints/last.ckpt" ] && resume=(--ckpt_path "$run/checkpoints/last.ckpt")
  # shellcheck disable=SC2086
  uv run terratorch fit $cfg --trainer.logger.init_args.save_dir "$LOCAL/$v" \
    --trainer.logger.init_args.version "seed$s" --seed_everything "$s" --data.init_args.num_workers "$NUM_WORKERS" \
    "${resume[@]}" "$@" >> "$log" 2>&1
  local rc=$?
  echo "$v seed$s fit exit=$rc $(date -Is)" | tee -a "$LOCAL/queue.txt"
  [ $rc -eq 0 ] || return $rc
  local ck; ck=$(ls -t "$run"/checkpoints/best-*.ckpt | head -1)  # newest = current best (saved only on improvement)
  # shellcheck disable=SC2086
  uv run terratorch validate $cfg --ckpt_path "$ck" --data.init_args.num_workers "$NUM_WORKERS" \
    --trainer.logger.init_args.save_dir "$LOCAL/$v" --trainer.logger.init_args.version "seed${s}_validate" \
    --trainer.callbacks+=floodseg.callbacks.SaveValPredictions --trainer.callbacks.out_dir="$run/logits_dev" >> "$log" 2>&1
  echo "$v seed$s validate exit=$? $(date -Is)" | tee -a "$LOCAL/queue.txt"
  local best; best=$(uv run python -c "import pandas as pd; print(pd.read_csv('$run/metrics.csv')['val/IoU_Flood'].max())")
  uv run python scripts/slice_counts.py --run "${v}_seed$s=$run/logits_dev" --expect "$best" --out "$LOCAL/counts" >> "$log" 2>&1
  echo "$v seed$s slice_counts exit=$? best=$best $(date -Is)" | tee -a "$LOCAL/queue.txt"
  rm -f "$run/checkpoints/last.ckpt"
  touch "$run/done"
  sync_keep
}

lane() {  # runs its specs one after another
  for spec in "$@"; do one_run "${spec%%:*}" "${spec##*:}" "${EXTRA[@]}"; done
}

EXTRA=("$@")
# "a:0 b:0 | c:0 d:0" gives the two lanes explicitly (e.g. to keep two Prithvi runs from sharing the
# 24 GB GPU); without "|" the specs alternate between the lanes.
L1=() L2=()
if [[ "$SPECS" == *"|"* ]]; then
  read -r -a L1 <<< "${SPECS%%|*}"
  read -r -a L2 <<< "${SPECS#*|}"
else
  read -r -a ALL <<< "$SPECS"
  for i in "${!ALL[@]}"; do if (( i % 2 == 0 )); then L1+=("${ALL[$i]}"); else L2+=("${ALL[$i]}"); fi; done
fi
( while true; do sleep 600; sync_keep; done ) &
SYNC=$!
lane "${L1[@]}" &
P1=$!
P2=
if [ ${#L2[@]} -gt 0 ]; then sleep 60; lane "${L2[@]}" & P2=$!; fi
wait $P1 ${P2:+$P2}
kill $SYNC
sync_keep
date -Is > "$KEEP/ALL_DONE"
echo "queue finished $(date -Is)" | tee -a "$KEEP/queue.txt"
if [ "${AUTO_STOP:-1}" = 1 ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
  sleep $(( ${STOP_GRACE_MIN:-45} * 60 ))
  runpodctl stop pod "$RUNPOD_POD_ID"
fi
