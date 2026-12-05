#!/usr/bin/env bash
# Experiment 4: spare attention heads and per-kind protection strength.
#
# Phase 1 learns English with half the MLP neurons AND a share of the attention heads frozen
# (FREEZE_HEADS, default the last 20% of heads in every layer). Frozen units get importance 0 in
# English's memory, so in phase 2 Spanish has free heads to repurpose instead of rewriting the
# heads English uses. Phase 2 (Spanish, nothing frozen) runs:
#
#   adamw              plain fine-tuning (baseline)
#   anchor_all         anchor loss on MLP neurons, heads and embeddings, one lambda (LAMBDA)
#   anchor_attn<X>     same, but attention heads use lambda X (e.g. anchor_attn0.1, anchor_attn10)
#
#   ./scripts/exp4_spare_heads.sh
#   FREEZE_HEADS=0.7:1.0 RUNS="adamw anchor_attn0.1" ./scripts/exp4_spare_heads.sh
#
# To try only the per-kind lambdas on an existing English checkpoint (no frozen heads), use
#   BASE=out/m130_exp1/1_english_wiki/ckpt.pt OUT=out/m130_exp4 RUNS="anchor_attn0.1 anchor_attn10" ./scripts/exp4_spare_heads.sh
source "$(dirname "$0")/common_4090.sh"
OUT=${OUT:-out/exp4_spare_heads}
FREEZE_HEADS=${FREEZE_HEADS:-0.8:1.0}
BASE=${BASE:-$OUT/1_${A}/ckpt.pt}
MEM=${MEM:-$(dirname "$BASE")/memory.pt}
RUNS=${RUNS:-"adamw anchor_all anchor_attn0.1 anchor_attn10"}
UNITS=${UNITS:-mlp,attn,emb}

if [ "$BASE" = "$OUT/1_${A}/ckpt.pt" ]; then
  run $OUT/1_${A} --data $A $MODEL --epochs $EPOCHS_EN --freeze_neurons 0.5:1.0 --freeze_heads $FREEZE_HEADS
fi
[ -f "$BASE" ] || { echo "missing $BASE"; exit 1; }
# --no_stats: only per-unit importance (no Shampoo matrices), small and fast
[ -f "$MEM" ] || python compute_memory.py --ckpt "$BASE" --data $A --data_dir $DATA_DIR --out "$MEM" --batch_size $BATCH --no_stats

SP="--data $B --init_from $BASE --epochs $EPOCHS_ES --eval_interval 250"
ANCHOR="--protect anchor --protect_lambda $LAMBDA --protect_units $UNITS --importance_from $MEM"
for r in $RUNS; do
  case $r in
    adamw)         run $OUT/adamw      $SP ;;
    anchor_all)    run $OUT/anchor_all $SP $ANCHOR ;;
    anchor_attn*)  run $OUT/$r         $SP $ANCHOR --protect_lambda_attn "${r#anchor_attn}" ;;
    *) echo "unknown run $r"; exit 1 ;;
  esac
done

python summary.py --out $OUT --a $A --b $B
python compare_matched.py $(for r in $RUNS; do echo $OUT/$r; done) --old $A --new $B
