#!/usr/bin/env bash
# Experiment 1: 2N neurons, half frozen while learning English; then Spanish with everything
# unfrozen, once without and once with the protection loss. Fixed number of epochs per phase.
source "$(dirname "$0")/common_4090.sh"
OUT=${OUT:-out/exp1_frozen_half}

run $OUT/1_${A}                --data $A $MODEL --epochs $EPOCHS_EN --freeze_neurons 0.5:1.0
run $OUT/2_${B}_noloss         --data $B --init_from $OUT/1_${A}/ckpt.pt --epochs $EPOCHS_ES
run $OUT/2_${B}_loss           --data $B --init_from $OUT/1_${A}/ckpt.pt --epochs $EPOCHS_ES $LOSS

python summary.py --out $OUT --a $A --b $B
