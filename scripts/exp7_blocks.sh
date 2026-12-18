#!/usr/bin/env bash
# Spanish fine-tuning with embeddings, tied output head and final normalization fixed.
# alternate updates even-numbered blocks then odd. random_half draws a fresh half each step.
# reverse updates one block per step from last to first. half_lr updates all blocks at half LR.
# AdamW observes all blocks on every step. Pass --skip_inactive_moments for the original runs.
# All start from BASE independently. Reuse the exp6 data checks, cache paths and comparison.
set -euo pipefail
export RUNS=${RUNS:-"alternate random_half reverse half_lr"}
export OUT=${OUT:-"$HOME/block-runs"}
export GRAD_ACCUM=${GRAD_ACCUM:-4}
exec "$(dirname "$0")/exp6_covariance.sh" "$@"
