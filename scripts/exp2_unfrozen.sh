#!/usr/bin/env bash
# Experiment 2: 2N neurons, all trainable while learning English; then Spanish, once without
# and once with the protection loss. Fixed number of epochs per phase.
source "$(dirname "$0")/common_4090.sh"
OUT=${OUT:-out/exp2_unfrozen}

run $OUT/1_${A}                --data $A $MODEL --epochs $EPOCHS_EN
run $OUT/2_${B}_noloss         --data $B --init_from $OUT/1_${A}/ckpt.pt --epochs $EPOCHS_ES
run $OUT/2_${B}_loss           --data $B --init_from $OUT/1_${A}/ckpt.pt --epochs $EPOCHS_ES $LOSS

python summary.py --out $OUT --a $A --b $B
