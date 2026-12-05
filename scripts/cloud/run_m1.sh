#!/usr/bin/env bash
# Run ON the pod with setsid/nohup. Sprint action M1 (docs/plan_mejora_sprint.md §3.1).
# For each model in $MODELS, one after another:
#   M0      repeat the current configuration with seed 0 (run-to-run variation),
#   search  Optuna TPE + median pruning on peru-dev (seed 0), with $WORKERS processes on one study,
#   confirm the $TOP best configurations with seeds 1 and 2 (the two seeds side by side).
#   setsid nohup bash scripts/cloud/run_m1.sh > /root/run_m1.log 2>&1 &
# Environment:
#   MODELS="unet terramind_v1_base"   N_unet=20 N_terramind_v1_base=10   WORKERS=1   TOP=3
#   SEARCH_MINUTES=<n>   no new trial starts n minutes after this script started (budget limit)
# Extra arguments go to terratorch, e.g. `-- --trainer.max_epochs=2` for a speed test.
# Runs write to the container disk ($LOCAL) and are copied to the volume ($KEEP) every
# 10 minutes and at the end. $KEEP/ALL_DONE marks the end.
set -uo pipefail
cd /workspace/peru-flood-segmentation
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR=/root/.cache/uv UV_PROJECT_ENVIRONMENT=/root/venv HF_HOME=/workspace/.cache/huggingface
NAME=${RUN_NAME:-m1}
LOCAL=/root/outputs/$NAME KEEP=/workspace/outputs/$NAME
mkdir -p "$LOCAL/logs" "$KEEP"
S="uv run python scripts/optuna_search.py"
MODELS=${MODELS:-"unet terramind_v1_base"}
WORKERS=${WORKERS:-1}
TOP=${TOP:-3}
N_unet=${N_unet:-20}
N_terramind_v1_base=${N_terramind_v1_base:-10}
deadline=()
[ -n "${SEARCH_MINUTES:-}" ] && deadline=(--deadline $(( $(date +%s) + SEARCH_MINUTES * 60 )))

( while true; do sleep 600; rsync -rlt "$LOCAL/" "$KEEP/"; done ) &
SYNC=$!
for m in $MODELS; do
  n=N_$m; n=${!n}
  log=$LOCAL/logs/chain_$m.log
  pids=()
  # The first worker repeats the current configuration (M0) before it joins the search.
  ( [ -f "$LOCAL/$m/lightning_logs/m0_seed0/done" ] || $S fixed --model "$m" --name m0_seed0 --seed 0 --out "$LOCAL" "$@"
    $S search --model "$m" --n-trials "$n" "${deadline[@]}" --out "$LOCAL" "$@" ) >> "$log" 2>&1 &
  pids+=($!)
  for w in $(seq 2 "$WORKERS"); do
    sleep 90  # let the first process create the study file
    # Each worker needs its own sampler seed, or all of them propose the same configurations.
    $S search --model "$m" --n-trials "$n" --sampler-seed "$w" "${deadline[@]}" --out "$LOCAL" "$@" >> "$log" 2>&1 &
    pids+=($!)
  done
  wait "${pids[@]}"
  pids=()
  for seed in 1 2; do
    $S confirm --model "$m" --top "$TOP" --seeds "$seed" --out "$LOCAL" "$@" >> "$log" 2>&1 &
    pids+=($!)
  done
  wait "${pids[@]}"
  echo "$m finished $(date -Is)" | tee -a "$LOCAL/queue.txt"
done
kill $SYNC
$S report --out "$LOCAL"
rsync -rlt "$LOCAL/" "$KEEP/"
date -Is > "$KEEP/ALL_DONE"
