#!/usr/bin/env bash
# Experiment 6, using the exp5 environment-variable convention.
# probe measures retention of unprotected Spanish updates. baseline runs plain AdamW.
# step filters each update, cumulative filters displacement from English, hard drops
# directions above HARD_THRESHOLD. attention runs step on attention alone.
# replay mixes English rows into Spanish batches. ewc adds a per-weight Fisher anchor.
# Relative paths are resolved from the caller, so the input tree may be read-only.
set -euo pipefail
launcher="$(dirname "$0")/exp6_covariance.py"
BASE=${BASE:-out/m130_exp1/1_english_wiki/ckpt.pt}
DATA_DIR=${DATA_DIR:-data}
OUT=${OUT:-$HOME/cov-runs}
read -r -a runs <<< "${RUNS:-probe}"
read -r -a steps <<< "${STEP_LAMBDAS:-0.1 1 10 100 1000}"
read -r -a cumulative <<< "${CUMULATIVE_LAMBDAS:-0.00001 0.0001 0.001 0.01}"

export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$OUT/inductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$OUT/triton}"
# Training subprocesses start in the code directory. Keep the caches anchored to OUT.
[[ $TORCHINDUCTOR_CACHE_DIR = /* ]] || TORCHINDUCTOR_CACHE_DIR="$PWD/$TORCHINDUCTOR_CACHE_DIR"
[[ $TRITON_CACHE_DIR = /* ]] || TRITON_CACHE_DIR="$PWD/$TRITON_CACHE_DIR"

args=(--base "$BASE" --data_dir "$DATA_DIR" --out "$OUT" --runs "${runs[@]}"
      --batch_size "${BATCH:-16}" --grad_accum "${GRAD_ACCUM:-4}" --epochs "${EPOCHS_ES:-1}"
      --eval_interval "${EVAL_INTERVAL:-250}" --eval_iters "${EVAL_ITERS:-50}"
      --final_eval_iters "${FINAL_EVAL_ITERS:-200}" --device "${DEVICE:-cuda}"
      --step "${steps[@]}" --cumulative "${cumulative[@]}" --threshold "${HARD_THRESHOLD:-1e-5}"
      --memory_batches "${MEMORY_BATCHES:-200}" --memory_batch_size "${MEMORY_BATCH_SIZE:-8}"
      --probe_steps "${PROBE_STEPS:-8}" --ewc "${EWC_LAMBDA:-10}")
[[ -z ${N_LAYER:-} ]] || args+=(--n_layer "$N_LAYER")
[[ -z ${N_HEAD:-} ]] || args+=(--n_head "$N_HEAD")
[[ -z ${N_EMBD:-} ]] || args+=(--n_embd "$N_EMBD")
[[ -z ${N:-} ]] || args+=(--n "$N")
[[ -z ${TARGET:-} ]] || args+=(--target "$TARGET")
[[ ${COMPILE:-1} != 1 ]] || args+=(--compile)
[[ ${METRICS_ONLY:-0} != 1 ]] || args+=(--metrics_only)
[[ ${RAW:-0} != 1 ]] || args+=(--raw)
exec python -B -u "$launcher" "${args[@]}" "$@"
