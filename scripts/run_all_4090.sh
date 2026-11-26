#!/usr/bin/env bash
# Both experiments, then the same prompts sent to the four Spanish-phase checkpoints.
set -euo pipefail
cd "$(dirname "$0")/.."
./scripts/exp1_frozen_half.sh
./scripts/exp2_unfrozen.sh
python compare_prompts.py
