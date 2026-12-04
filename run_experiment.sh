#!/usr/bin/env bash
# Spare-capacity experiment: does protecting already-used neurons reduce forgetting
# when the network has unused neurons available?
#
#   1. net1:      N neurons, trained on code from scratch      -> target code loss L*
#   2. ref_N:     N neurons, English, then code until loss L*  (forgetting with no spare capacity)
#   3. net2:      2N neurons, second half frozen, trained on English
#   4. from net2, train on code until code loss L*, with:
#        unfrozen          everything trainable (baseline: does spare capacity alone help?)
#        freeze_english    first half (the English neurons) stays frozen (the "ideal" split)
#        anchor_<lambda>   everything trainable + anchor loss on previously used neurons
#        scale_<lambda>    everything trainable + smaller updates for previously used neurons
#   5. print a table of English perplexity before/after and steps needed
#
# Every setting can be overridden from the environment, e.g.
#   N_LAYER=4 N_EMBD=128 N=512 ITERS=1000 ./run_experiment.sh
set -euo pipefail
export PYTHONUNBUFFERED=1   # print progress immediately, even when piped through tee

A=${A:-english}            # first task (should not be forgotten)
B=${B:-code}               # second task
N_LAYER=${N_LAYER:-4}
N_HEAD=${N_HEAD:-4}
N_EMBD=${N_EMBD:-256}
N=${N:-1024}               # MLP neurons per layer of the small network (net2 gets 2N)
BLOCK=${BLOCK:-128}
BATCH=${BATCH:-32}
ITERS=${ITERS:-3000}       # training steps for net1, ref_N phase 1, net2 phase 1
MAX_ITERS_B=${MAX_ITERS_B:-$((ITERS * 2))}   # cap for the "train on B until L*" phases
EVAL_ITERS=${EVAL_ITERS:-40}
ANCHOR_LAMBDAS=${ANCHOR_LAMBDAS-"1 10"}
SCALE_LAMBDAS=${SCALE_LAMBDAS-"10 100"}        # set to "" to skip; same for ANCHOR_LAMBDAS
ZERO_FROZEN_OUT=${ZERO_FROZEN_OUT:-0}        # 1 = frozen half starts with output weights 0
OUT=${OUT:-out/exp}
DATA_DIR=${DATA_DIR:-data}
EXTRA=${EXTRA:-}           # extra args for every train.py call, e.g. "--device cpu"
TAGS=${TAGS:-0}            # 1 = prepend a <english>/<code> domain token to every window
[ "$TAGS" = 1 ] && EXTRA="$EXTRA --domain_tags"

for c in "$A" "$B"; do
  [ -f "$DATA_DIR/$c/meta.json" ] || python prepare_data.py --corpus "$c" --out_dir "$DATA_DIR"
done

MODEL="--n_layer $N_LAYER --n_head $N_HEAD --n_embd $N_EMBD --block_size $BLOCK"
COMMON="--data_dir $DATA_DIR --eval_data $A,$B --batch_size $BATCH --eval_iters $EVAL_ITERS --eval_interval 500 $EXTRA"
ZERO=""; [ "$ZERO_FROZEN_OUT" = 1 ] && ZERO="--zero_frozen_out"

run() {  # run <name> <args...>: skip if already finished, so the script can be resumed
  local name=$1; shift
  if [ -f "$OUT/$name/ckpt.pt" ]; then echo "== $name: done, skipping"; return; fi
  echo "== $name"
  python train.py --out_dir "$OUT/$name" $COMMON "$@" 2>&1 | tee "$OUT/$name.txt" | grep -E "^iter [0-9]+ (eval|final)|stopping|\]|share|^device"
}
mkdir -p "$OUT"

# 1. target loss on B from a network with N neurons
run net1_${B} --data $B $MODEL --mlp_hidden $N --max_iters $ITERS
TARGET=$(python -c "import json; print(json.load(open('$OUT/net1_${B}/final.json'))['final']['$B']['loss'])")
echo "target $B loss L* = $TARGET"
STOP="--stop_at_loss $TARGET --max_iters $MAX_ITERS_B --warmup_iters 50"

# 2. reference: N neurons, A then B
run refN_1_${A} --data $A $MODEL --mlp_hidden $N --max_iters $ITERS
run refN_2_${B} --data $B --init_from $OUT/refN_1_${A}/ckpt.pt $STOP

# 3. 2N neurons, second half frozen, trained on A
run net2_1_${A} --data $A $MODEL --mlp_hidden $((2 * N)) --max_iters $ITERS --freeze_neurons 0.5:1.0 $ZERO

# 4. B until L*, different ways
P1=$OUT/net2_1_${A}/ckpt.pt
run net2_2_unfrozen       --data $B --init_from $P1 $STOP
run net2_2_freeze_${A}    --data $B --init_from $P1 $STOP --freeze_neurons 0.0:0.5
for l in $ANCHOR_LAMBDAS; do
  run net2_2_anchor_$l    --data $B --init_from $P1 $STOP --protect anchor --protect_lambda $l
done
for l in $SCALE_LAMBDAS; do
  run net2_2_scale_$l     --data $B --init_from $P1 $STOP --protect scale --protect_lambda $l
done

# 5. results
python summary.py --out "$OUT" --a $A --b $B
