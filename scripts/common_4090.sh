#!/usr/bin/env bash
# Shared settings for the RTX 4090 experiments. Every value can be overridden from the
# environment, e.g.   EPOCHS_ES=2 LAMBDA=10 ./scripts/exp1_frozen_half.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1   # print progress immediately, even when piped through tee

A=${A:-english_wiki}         # first language (the one we don't want to forget)
B=${B:-spanish}              # second language
MAX_TOKENS=${MAX_TOKENS:-200000000}   # tokens prepared per corpus (2% go to validation)
DATA_DIR=${DATA_DIR:-data}

# model: 8 layers, 512 dim. N=2048 neurons per MLP layer for the "N" network; both experiments
# use 2N = 4096 neurons, so they differ only in whether half is frozen during the English phase.
N_LAYER=${N_LAYER:-8}
N_HEAD=${N_HEAD:-8}
N_EMBD=${N_EMBD:-512}
N=${N:-2048}
BLOCK=${BLOCK:-512}

# training: 32 x 512 x 2 = 32,768 tokens per step
BATCH=${BATCH:-32}
GRAD_ACCUM=${GRAD_ACCUM:-2}
LR=${LR:-6e-4}
MIN_LR=${MIN_LR:-6e-5}
EPOCHS_EN=${EPOCHS_EN:-1}    # passes over the English train set
EPOCHS_ES=${EPOCHS_ES:-1}    # passes over the Spanish train set
EVAL_INTERVAL=${EVAL_INTERVAL:-500}
EVAL_ITERS=${EVAL_ITERS:-50}
FINAL_EVAL_ITERS=${FINAL_EVAL_ITERS:-200}

# "the loss": protection of neurons that already had gradient pushed through them
PROTECT=${PROTECT:-anchor}   # anchor (loss term) or scale (smaller updates)
LAMBDA=${LAMBDA:-1}

COMPILE=${COMPILE:-1}
EXTRA=${EXTRA:-}

for c in "$A" "$B"; do
  [ -f "$DATA_DIR/$c/meta.json" ] || python prepare_data.py --corpus "$c" --max_tokens "$MAX_TOKENS" --out_dir "$DATA_DIR"
done

MODEL="--n_layer $N_LAYER --n_head $N_HEAD --n_embd $N_EMBD --block_size $BLOCK --mlp_hidden $((2 * N))"
COMMON="--data_dir $DATA_DIR --eval_data $A,$B --batch_size $BATCH --grad_accum $GRAD_ACCUM --lr $LR --min_lr $MIN_LR
        --eval_interval $EVAL_INTERVAL --eval_iters $EVAL_ITERS --final_eval_iters $FINAL_EVAL_ITERS $EXTRA"
[ "$COMPILE" = 1 ] && COMMON="$COMMON --compile"
LOSS="--protect $PROTECT --protect_lambda $LAMBDA"

run() {  # run <out_dir> <args...>: skips runs that already finished, so a script can be resumed.
  # A failed run (e.g. out of memory) is reported and the script moves on to the next run; it has
  # no ckpt.pt, so re-running the script retries it.
  local out=$1; shift
  if [ -f "$out/ckpt.pt" ]; then echo "== $out: done, skipping"; return; fi
  echo "== $out"
  mkdir -p "$out"
  if ! python train.py --out_dir "$out" $COMMON "$@" 2>&1 | tee "$out/train.txt"; then
    echo "== $out FAILED (see $out/train.txt), continuing with the next run" | tee -a "${FAILED_LOG:-out/failed_runs.txt}"
  fi
}
