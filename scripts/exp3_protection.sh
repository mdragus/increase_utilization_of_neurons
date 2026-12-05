#!/usr/bin/env bash
# Experiment 3: optimizers and whole-network protection. Every run starts from the same English
# checkpoint and trains on Spanish with NOTHING frozen:
#
#   adamw            plain fine-tuning (baseline)
#   muon             Muon instead of AdamW for the hidden matrices, no protection
#   shampoo          Shampoo, no memory
#   shampoo_memory   Shampoo whose preconditioner starts with English's gradient statistics
#   anchor_all       AdamW + anchor loss on MLP neurons, attention heads and token embeddings
#   muon_anchor_all  Muon + the same anchor loss
#
# English's memory (importance per unit + Shampoo statistics) is computed once from the English
# checkpoint by compute_memory.py. Results: compare_matched.py compares the runs at equal Spanish
# perplexity, plus the usual summary table.
#
#   ./scripts/exp3_protection.sh
#   RUNS="adamw anchor_all" LAMBDA=0.3 ./scripts/exp3_protection.sh
source "$(dirname "$0")/common_4090.sh"
BASE=${BASE:-out/exp1_frozen_half/1_${A}/ckpt.pt}
OUT=${OUT:-out/exp3_protection}
MEM=${MEM:-$(dirname "$BASE")/memory.pt}
RUNS=${RUNS:-"adamw muon shampoo shampoo_memory anchor_all muon_anchor_all"}
MEMORY_WEIGHT=${MEMORY_WEIGHT:-100}
SHAMPOO_ROOT=${SHAMPOO_ROOT:-2}
PRECOND_EVERY=${PRECOND_EVERY:-200}
UNITS=${UNITS:-mlp,attn,emb}
LAMBDA_MLP=${LAMBDA_MLP:-}; LAMBDA_ATTN=${LAMBDA_ATTN:-}; LAMBDA_EMB=${LAMBDA_EMB:-}  # per-kind overrides of LAMBDA

[ -f "$BASE" ] || { echo "missing $BASE: run scripts/exp1_frozen_half.sh first (or set BASE=...)"; exit 1; }
[ -f "$MEM" ] || python compute_memory.py --ckpt "$BASE" --data $A --data_dir $DATA_DIR --out "$MEM" --batch_size $BATCH

SP="--data $B --init_from $BASE --epochs $EPOCHS_ES --eval_interval 250"
SH="--optimizer shampoo --precond_every $PRECOND_EVERY --shampoo_root $SHAMPOO_ROOT"
ANCHOR="--protect anchor --protect_lambda $LAMBDA --protect_units $UNITS --importance_from $MEM"
[ -n "$LAMBDA_MLP" ] && ANCHOR="$ANCHOR --protect_lambda_mlp $LAMBDA_MLP"
[ -n "$LAMBDA_ATTN" ] && ANCHOR="$ANCHOR --protect_lambda_attn $LAMBDA_ATTN"
[ -n "$LAMBDA_EMB" ] && ANCHOR="$ANCHOR --protect_lambda_emb $LAMBDA_EMB"
for r in $RUNS; do
  case $r in
    adamw)           run $OUT/adamw           $SP ;;
    muon)            run $OUT/muon            $SP --optimizer muon ;;
    shampoo)         run $OUT/shampoo         $SP $SH ;;
    shampoo_memory)  run $OUT/shampoo_memory  $SP $SH --memory "$MEM" --memory_weight $MEMORY_WEIGHT ;;
    anchor_all)      run $OUT/anchor_all      $SP $ANCHOR ;;
    muon_anchor_all) run $OUT/muon_anchor_all $SP --optimizer muon $ANCHOR ;;
    *) echo "unknown run $r"; exit 1 ;;
  esac
done

python summary.py --out $OUT --a $A --b $B
python compare_matched.py $OUT/*/ --old $A --new $B
