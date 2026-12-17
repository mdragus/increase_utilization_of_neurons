#!/usr/bin/env bash
# Experiment 5: standard baselines and seeds for the blog post. Every run starts from the same
# English checkpoint (BASE) and trains Spanish with nothing frozen, like exp3:
#
#   ewc<L>            Elastic Weight Consolidation: per-WEIGHT importance (diagonal Fisher) with
#                     lambda L. Our anchor is the per-UNIT version of this. (EWC_LAMBDAS)
#   replay<F>         plain fine-tuning with a share F of every batch taken from English (REPLAY_FRACS)
#   anchor_uniform<L> the anchor with the SAME importance for every unit (lambda L): the control
#                     showing whether picking the important units matters, or only slowing down
#                     all learning (UNIFORM_LAMBDAS)
#   usage<L>          protection 2: activating an MLP neuron costs L x its accumulated gradient
#                     (English + Spanish so far), so Spanish prefers neurons nothing trained much
#   usage_anchor<L>   the same plus the anchor (LAMBDA), so old neurons can't simply be silenced
#                     (USAGE_LAMBDAS for both)
#   adamw_seed<S>     plain fine-tuning, another data-order seed (SEEDS)
#   anchor_all_seed<S> anchor on MLP neurons, heads and embeddings, another seed (SEEDS)
#
#   BASE=out/m130_exp1/1_english_wiki/ckpt.pt OUT=out/m130_exp5 ./scripts/exp5_baselines.sh
#   RUNS="ewc replay" EWC_LAMBDAS="10 100" ./scripts/exp5_baselines.sh
source "$(dirname "$0")/common_4090.sh"
BASE=${BASE:-out/exp1_frozen_half/1_${A}/ckpt.pt}
OUT=${OUT:-out/exp5_baselines}
MEM=${MEM:-$(dirname "$BASE")/memory.pt}
FISHER=${FISHER:-$(dirname "$BASE")/fisher.pt}
RUNS=${RUNS:-"ewc replay uniform seeds"}
UNIFORM_LAMBDAS=${UNIFORM_LAMBDAS:-"$LAMBDA"}
USAGE_LAMBDAS=${USAGE_LAMBDAS:-"1 10"}
EWC_LAMBDAS=${EWC_LAMBDAS:-"1 10 100"}
REPLAY_FRACS=${REPLAY_FRACS:-"0.05 0.2"}   # rounded to whole rows: with BATCH=16, 1 row = 6.25%
SEEDS=${SEEDS:-"2 3"}
UNITS=${UNITS:-mlp,attn,emb}

[ -f "$BASE" ] || { echo "missing $BASE (set BASE=...)"; exit 1; }
SP="--data $B --init_from $BASE --epochs $EPOCHS_ES --eval_interval 250"
names=()
for r in $RUNS; do
  case $r in
    ewc)
      [ -f "$FISHER" ] || python compute_memory.py --ckpt "$BASE" --data $A --data_dir $DATA_DIR --out "$FISHER" \
                            --batch_size $BATCH --no_stats --fisher
      for l in $EWC_LAMBDAS; do
        run $OUT/ewc$l $SP --protect ewc --protect_lambda $l --importance_from "$FISHER"; names+=(ewc$l)
      done ;;
    replay)
      for f in $REPLAY_FRACS; do
        run $OUT/replay$f $SP --replay_data $A --replay_frac $f; names+=(replay$f)
      done ;;
    uniform)
      [ -f "$MEM" ] || python compute_memory.py --ckpt "$BASE" --data $A --data_dir $DATA_DIR --out "$MEM" \
                         --batch_size $BATCH --no_stats
      for l in $UNIFORM_LAMBDAS; do
        run $OUT/anchor_uniform$l $SP --protect anchor --protect_lambda $l --protect_units $UNITS \
            --importance_from "$MEM" --uniform_importance; names+=(anchor_uniform$l)
      done ;;
    usage)
      for l in $USAGE_LAMBDAS; do run $OUT/usage$l $SP --usage_lambda $l; names+=(usage$l); done ;;
    usage_anchor)
      [ -f "$MEM" ] || python compute_memory.py --ckpt "$BASE" --data $A --data_dir $DATA_DIR --out "$MEM" \
                         --batch_size $BATCH --no_stats
      for l in $USAGE_LAMBDAS; do
        run $OUT/usage_anchor$l $SP --usage_lambda $l --protect anchor --protect_lambda $LAMBDA \
            --protect_units $UNITS --importance_from "$MEM"; names+=(usage_anchor$l)
      done ;;
    seeds)
      [ -f "$MEM" ] || python compute_memory.py --ckpt "$BASE" --data $A --data_dir $DATA_DIR --out "$MEM" \
                         --batch_size $BATCH --no_stats
      for s in $SEEDS; do
        run $OUT/adamw_seed$s $SP --seed $s; names+=(adamw_seed$s)
        run $OUT/anchor_all_seed$s $SP --seed $s --protect anchor --protect_lambda $LAMBDA \
            --protect_units $UNITS --importance_from "$MEM"; names+=(anchor_all_seed$s)
      done ;;
    *) echo "unknown run $r"; exit 1 ;;
  esac
done

python summary.py --out $OUT --a $A --b $B
python compare_matched.py $(for n in "${names[@]}"; do echo $OUT/$n; done) --old $A --new $B
echo "to compare with exp3/exp4 runs too:  python compare_matched.py $OUT/*/ out/<exp3 dir>/*/ --old $A --new $B"
