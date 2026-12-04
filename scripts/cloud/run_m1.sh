#!/usr/bin/env bash
# Run ON the pod with setsid/nohup. Sprint action M1 (docs/plan_mejora_sprint.md §3.1):
# for U-Net and TerraMind, side by side on the same GPU,
#   M0     repeat the current configuration with seed 0 (run-to-run variation),
#   search Optuna TPE + median pruning on peru-dev (20 and 10 trials, seed 0),
#   confirm the 3 best configurations with seeds 1 and 2.
#   setsid nohup bash scripts/cloud/run_m1.sh > /root/run_m1.log 2>&1 &
#   N_UNET=2 N_TERRAMIND=1 bash scripts/cloud/run_m1.sh -- --trainer.max_epochs=2   # speed test
# Runs write to the container disk ($LOCAL) and are copied to the volume ($KEEP) every
# 10 minutes and at the end. $KEEP/ALL_DONE marks the end. A restart resumes: finished
# runs and trials are kept, the interrupted one starts again.
set -uo pipefail
cd /workspace/peru-flood-segmentation
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR=/root/.cache/uv UV_PROJECT_ENVIRONMENT=/root/venv HF_HOME=/workspace/.cache/huggingface
NAME=${RUN_NAME:-m1}
LOCAL=/root/outputs/$NAME KEEP=/workspace/outputs/$NAME
mkdir -p "$LOCAL/logs" "$KEEP"
S="uv run python scripts/optuna_search.py"

chain() {
  local m=$1 n=$2; shift 2
  [ -f "$LOCAL/$m/lightning_logs/m0_seed0/done" ] || $S fixed --model "$m" --name m0_seed0 --seed 0 --out "$LOCAL" "$@"
  $S search --model "$m" --n-trials "$n" --out "$LOCAL" "$@"
  $S confirm --model "$m" --top 3 --seeds 1 2 --drop-other-checkpoints --out "$LOCAL" "$@"
  echo "$m chain finished $(date -Is)"
}

( while true; do sleep 600; rsync -rlt "$LOCAL/" "$KEEP/"; done ) &
SYNC=$!
chain unet "${N_UNET:-20}" "$@" >> "$LOCAL/logs/chain_unet.log" 2>&1 &
P1=$!
chain terramind_v1_base "${N_TERRAMIND:-10}" "$@" >> "$LOCAL/logs/chain_terramind_v1_base.log" 2>&1 &
P2=$!
wait $P1 $P2
kill $SYNC
$S report --out "$LOCAL"
rsync -rlt --delete "$LOCAL/" "$KEEP/"
date -Is > "$KEEP/ALL_DONE"
