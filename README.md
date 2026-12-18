# Increase utilization of neurons

Goal: a training objective that makes a transformer learn new data with **unused** neurons
instead of overwriting neurons that already store information, to reduce catastrophic forgetting.

This first step is a small GPT (based on [nanoGPT](https://github.com/karpathy/nanoGPT)) that trains on a laptop:

- **ReLU instead of GELU** in the MLP, so a neuron is either exactly off or on.
- **Per-neuron statistics** (firing frequency, mean activation, output-weight norm) for every MLP layer.
- **Two-phase training**: train on corpus A, continue on corpus B, and track A's perplexity (forgetting).

## Setup

```bash
pip install -r requirements.txt
```

## Data

```bash
python prepare_data.py --corpus english --max_tokens 20000000   # TinyStories
python prepare_data.py --corpus code    --max_tokens 20000000   # Python (codeparrot)
python prepare_data.py --corpus spanish --max_tokens 20000000   # Spanish Wikipedia
```

Any local text file also works: `--corpus mytext --text_file file.txt`.
`--tokenizer bytes` uses raw UTF-8 bytes (vocab 256, no download; smaller model).
All corpora used in one run must share a tokenizer.

## Train

```bash
# Phase 1: English from scratch
python train.py --data english --eval_data english,code --out_dir out/phase1

# Phase 2: continue on code; English perplexity going up = forgetting
python train.py --data code --eval_data english,code --init_from out/phase1/ckpt.pt --out_dir out/phase2 --warmup_iters 50

# Look at what it learned
python sample.py --ckpt out/phase1/ckpt.pt --prompt "Once upon a time"
```

The device is picked automatically (CUDA, Apple MPS, or CPU). Default model: 6 layers, 6 heads,
384 dim, context 256 (~10.7M non-embedding params + 19M in the GPT-2 embedding).
On a slow CPU, try `--n_layer 4 --n_head 4 --n_embd 256 --block_size 128 --batch_size 16`.

Each eval prints, per eval corpus and per layer:

- `dead`: fraction of neurons that never fired on that corpus' eval tokens
- `used`: fraction firing on more than `--used_threshold` (default 1%) of tokens
- `overlap A|B`: Jaccard overlap between the neurons used on A and on B

Everything is logged to `<out_dir>/log.jsonl`. The checkpoint stores the per-neuron stats on
the training corpus, to be used later to decide which neurons to protect in the next phase.

## Spare-capacity experiment

`run_experiment.sh` tests whether a network with unused neurons forgets less when we protect
the neurons earlier training already pushed gradient through:

1. `net1`: N neurons per MLP layer, trained on code. Its final code loss is the target L*.
2. `refN`: N neurons, English, then code until code loss reaches L* (no spare capacity).
3. `net2`: 2N neurons, second half frozen, trained on English.
4. From `net2`, train on code until L*, in four ways: everything unfrozen; English half kept frozen;
   `--protect anchor` (loss penalty on moving previously used neurons); `--protect scale`
   (smaller updates for previously used neurons).
5. `summary.py` prints English perplexity before/after each code phase, the steps needed, and the
   share of the gradient that went into previously used neurons.

```bash
./run_experiment.sh                                   # defaults: 4 layers, 256 dim, N=1024
N_EMBD=128 N=512 ITERS=1000 ./run_experiment.sh       # smaller / faster
```

Neuron importance = accumulated squared gradient through each neuron, saved in every checkpoint
(see `neuron_control.py`).

### Domain tags

`--domain_tags` (or `TAGS=1 ./run_experiment.sh`) puts a token like `<english>` or `<code>` at
position 0 of every training and eval window, so the model can tell the corpora apart. Use it in
every phase of a run. `eval_tags.py` checks whether the model actually uses the tag, by scoring
each corpus with each tag.

## RTX 4090 experiments (English Wikipedia → Spanish Wikipedia)

```bash
./scripts/exp1_frozen_half.sh   # 2N neurons, half frozen for English; then Spanish without / with the loss
./scripts/exp2_unfrozen.sh      # 2N neurons, all trainable for English; then Spanish without / with the loss
python compare_prompts.py       # same random English + Spanish prompt to the 4 Spanish-phase checkpoints
./scripts/run_all_4090.sh       # all of the above
```

Settings live in `scripts/common_4090.sh` and can be overridden from the environment
(e.g. `EPOCHS_ES=2 LAMBDA=10 ./scripts/exp1_frozen_half.sh`). Defaults: 200M tokens per corpus,
1 epoch per phase, 8 layers, 512 dim, 4096 MLP neurons per layer, context 512, 32k tokens per step,
anchor loss with lambda 1. Finished runs are skipped, so a script can be re-run after an interruption.
Results: `out/exp1_frozen_half/` and `out/exp2_unfrozen/`, with a summary table printed at the end.

Perplexities of English and Spanish are not comparable with each other (the GPT-2 tokenizer splits
Spanish into more tokens); compare each language before vs after the Spanish phase.

## Experiment 3: optimizers and whole-network protection

```bash
./scripts/exp3_protection.sh    # needs the English checkpoint from exp1_frozen_half.sh
```

Starts from the English checkpoint (`BASE`, default experiment 1's) and trains Spanish with nothing
frozen: AdamW, Muon, Shampoo, Shampoo with English memory, and the anchor loss on MLP neurons,
attention heads and token embeddings (with AdamW and with Muon). It ends with
`compare_matched.py`, which compares the runs at equal Spanish perplexity.

New pieces:

- `optim.py`: `--optimizer muon|shampoo` for the hidden matrices (Q, K, V handled separately);
  embeddings, norms and the output layer stay on AdamW. Updates are scaled to AdamW's typical
  size, so the learning rate schedule and weight decay are shared.
- `compute_memory.py`: from a trained checkpoint, the importance of every unit (MLP neuron,
  attention head, token, position) and the Shampoo statistics of every hidden matrix on a task.
- `protection.py`: `--protect anchor --protect_units mlp,attn,emb --importance_from memory.pt`.
- `--memory memory.pt --memory_weight X` (Shampoo): directions the earlier task used get small
  steps; `--shampoo_root 2` (or 1) makes that stronger than standard Shampoo's 4.
- Logs now split dead/used neuron fractions into neurons earlier phases used ("old") and the rest.

## Experiment 4: spare attention heads and per-kind protection

```bash
./scripts/exp4_spare_heads.sh
```

Phase 1 learns English with half the MLP neurons **and** the last 20% of attention heads frozen
(`FREEZE_HEADS=0.8:1.0`, `--freeze_heads`). Frozen units get importance 0 in English's memory
(`compute_memory.py` reads the checkpoint's freeze settings; `--keep_frozen_importance` turns this
off), so in phase 2 Spanish has untouched heads to repurpose instead of rewriting English's.
Phase 2 (Spanish, nothing frozen): `adamw`, `anchor_all`, and `anchor_attn<X>`, the anchor loss with
lambda X for attention heads only (`--protect_lambda_attn X`; also `--protect_lambda_mlp`,
`--protect_lambda_emb`). Default runs: `adamw anchor_all anchor_attn0.1 anchor_attn10`.

Per-kind lambdas on an existing English checkpoint, without frozen heads:

```bash
BASE=out/m130_exp1/1_english_wiki/ckpt.pt OUT=out/m130_exp4 RUNS="anchor_attn0.1 anchor_attn10" ./scripts/exp4_spare_heads.sh
```

(`exp3_protection.sh` also takes `LAMBDA_MLP`, `LAMBDA_ATTN`, `LAMBDA_EMB`.)

## Experiment 5: baselines and seeds

```bash
BASE=out/m130_exp1/1_english_wiki/ckpt.pt OUT=out/m130_exp5 ./scripts/exp5_baselines.sh
```

From the same English checkpoint, Spanish with nothing frozen:

- `ewc<L>`: Elastic Weight Consolidation, `--protect ewc`. A per-weight importance (diagonal
  Fisher, `compute_memory.py --fisher`) pulls important weights back to their English values.
  Our anchor is the per-unit version of this. The Fisher is normalized to mean 1 over the whole
  network and is dominated by the token embeddings, so hidden weights need a large lambda
  (`EWC_LAMBDAS`, default `1 10 100`).
- `replay<F>`: plain fine-tuning with a share F of every batch taken from English
  (`--replay_data english_wiki --replay_frac F`, rounded to whole rows).
- `anchor_uniform<L>`: the control. The same anchor, but every unit gets the same importance
  (`--uniform_importance`; at equal lambda the total pull is the same, only where it lands differs).
  If it matches `anchor_all`, picking the important units doesn't matter, only slowing learning does.
- `usage<L>` (protection 2, `--usage_lambda L`): every MLP neuron has a cost proportional to the
  gradient it has accumulated (earlier phases from the checkpoint history, plus this phase as it
  goes; `--usage_no_accumulate` freezes it at the earlier phases). The loss adds cost x activation,
  so firing well-trained neurons is expensive and new learning should move to untrained ones.
  Toy test: in some layers new neurons take over, but in others the model lowers the cost by
  silencing old neurons on every input, which rewrites them. `usage_anchor<L>` adds the anchor to
  hold the old neurons in place.
- `adamw_seed<S>`, `anchor_all_seed<S>`: the exp3 runs with other data-order seeds (`SEEDS`).

### Language-selective neurons

Every eval with two corpora now classifies each MLP neuron by how often it fires on each:
selective for one corpus (used there and firing >= 10x more often, `--selectivity_ratio`),
shared, rarely used, or dead, split into old/new neurons after a first phase. For existing
checkpoints:

```bash
python neuron_selectivity.py out/exp1_frozen_half/*/ckpt.pt
```

## Experiment 6 · Activation covariance on a 4090

The launcher expects an English Wikipedia checkpoint and prepared `english_wiki` and
`spanish` directories with `meta.json`, `train.bin` and `val.bin`. It reads these inputs
without modifying them. Use a writable output directory outside the read-only mount.
Only PyTorch with CUDA and NumPy are needed for prepared data.

### RunPod quick start

For a pod with an existing checkout, fetch main and put the code in a separate
writable working tree. This leaves the existing branch and data symlinks untouched.

```bash
cd ~/increase_utilization_of_neurons
git fetch origin main
git worktree add --detach /root/cov-code FETCH_HEAD
df -h /root
```

If already using the updated source, use that directory in place of /root/cov-code.

### Bash launcher with experiment 5 settings

Run this from the mounted project directory containing `data/` and `out/`. The code can
live elsewhere. Adjust the first line if your mounted project has a different path.

```bash
cd /workspace
set -o pipefail
BASE=out/m130_exp1/1_english_wiki/ckpt.pt OUT=/root/cov-runs RUNS="probe" \
  N_LAYER=12 N_HEAD=10 N_EMBD=640 N=2560 BATCH=16 GRAD_ACCUM=4 \
  bash /root/cov-code/scripts/exp6_covariance.sh 2>&1 | tee /root/cov-probe.log

BASE=out/m130_exp1/1_english_wiki/ckpt.pt OUT=/root/cov-runs RUNS="baseline step cumulative hard" \
  STEP_LAMBDAS=1 CUMULATIVE_LAMBDAS=0.001 BATCH=16 GRAD_ACCUM=4 METRICS_ONLY=1 \
  bash /root/cov-code/scripts/exp6_covariance.sh 2>&1 | tee /root/cov-pilot.log
```

The Bash defaults match the 16 × 4 setup with `COMPILE=1` and `FINAL_EVAL_ITERS=200`.
The optional architecture variables check the checkpoint, with `2*N` MLP neurons.
Use `DATA_DIR` for a different data path. Omit `METRICS_ONLY=1` to keep Spanish weights.
The Python interface below has independent defaults.

### Python launcher

From the extracted source directory, run `cd /root/cov-code` if needed.

In Bash, adjust the two mounted paths below to match your files. The default probe
samples 200 random English batches of 8 windows, computes the eigendecompositions
once, then measures 8 unfiltered Spanish AdamW steps. It writes a per-matrix
`probe.json` and prints its path. No checkpoint is trained to completion in this stage.

```bash
BASE=/workspace/out/m130_exp1/1_english_wiki/ckpt.pt
DATA=/workspace/data
OUT=/root/cov-runs
mkdir -p "$OUT"
export TORCHINDUCTOR_CACHE_DIR="$OUT/inductor" TRITON_CACHE_DIR="$OUT/triton"
covrun() {
  python -B -u scripts/exp6_covariance.py --base "$BASE" --data_dir "$DATA" --out "$OUT" "$@"
}
covrun --runs probe
```

Start with a four-run comparison. Each run starts at the original English checkpoint.
Use a terminal multiplexer if you plan to disconnect. Define the function inside that session.

```bash
set -o pipefail
covrun --metrics_only --runs baseline step cumulative hard --step 1 --cumulative 0.001 \
  2>&1 | tee "$OUT/pilot.log"
```

The full comparison reuses completed runs with the same settings. The step and
attention-only sweeps default to 0.1, 1, 10, 100, 1000. Cumulative defaults to
0.00001, 0.0001, 0.001, 0.01. Pass `--step` and `--cumulative` to narrow these grids.
For a raw second-moment ablation add `--raw`. Add `--compile` to opt into torch.compile.

```bash
covrun --metrics_only --runs baseline step cumulative hard attention replay ewc \
  2>&1 | tee "$OUT/sweep.log"
```

- `baseline` trains with AdamW alone. `step` filters AdamW's complete update, including weight decay.
  `cumulative` applies the same filter to total displacement from the English checkpoint.
  `attention` uses step protection only on attention. No extra loss is added in these modes.
- `hard` retains directions at or below `--threshold` (default 1e-5). This is a numerical
  cutoff. A full-rank matrix can have no retained directions. LayerNorm and biases remain trainable.
- `replay` mixes English rows into Spanish batches. Nominal 5% and 20% become 6.25% and
  18.75% with the default 16 rows. Use `--batch_size 20` for exact fractions, consistently across runs.
  `ewc` uses a per-weight Fisher anchor with lambda 10 by default. The Fisher is computed separately.
- Defaults are 16 rows, 2 gradient accumulation steps, one Spanish epoch, 50 evaluation
  batches every 250 steps and AdamW with a 6e-4 to 6e-5 schedule. If memory is tight,
  use `--batch_size 8 --grad_accum 4` for all runs. The checkpoint determines context length.
- The launcher compares the selected runs at the worst final Spanish perplexity by default.
  If a run stalls near initialization, rerun the same command with `--target 15` (replace
  15 with a meaningful Spanish perplexity). Runs that do not reach the target show `never`.
- `--metrics_only` saves logs and final metrics without Spanish weights. Omit it for
  checkpoint-producing runs in a separate directory. Completed runs are skipped. Interrupted
  runs are kept separately and restart from the English checkpoint. Use a fresh `--out` if
  changing the training implementation. Copy results to persistent storage before removing the pod.

### What is stored and measured

`compute_memory.py --act_cov` is a forward-only alternative to the Fisher and Shampoo
passes. The file stores eigenpairs of each uncentered second moment and token/position
frequencies. A checkpoint digest prevents accidentally applying another base model's memory.
Q, K and V use the same input. The attention output and both MLP matrices have separate
statistics. Frozen English units are included because their activations can affect English.

Each spectrum is divided by its own mean unless `--cov_raw` is passed to `train.py`.
A direction of energy s gets gain 1 / (1 + lambda * s). For the tied token weight, s is
the sum of the row's input frequency and the final hidden-state eigenvalue. Position
embeddings use just their lookup frequencies. `train.py` accepts `--protect cov_step`,
`cov_cumulative`, `cov_hard` or `cov_probe` with `--importance_from <cov.pt>` and
`--protect_units mlp,attn,emb` (the covariance default). Use `--protect_lambda` for soft
modes and `--cov_threshold` for hard projection. Partial freezing during this phase is
incompatible with mixing columns.

The probe reports the mean gain and the norm of filtered updates divided by the norm
of the actual unprotected updates, pooling squared norms across steps and protected
parameters. It measures immediate step filtering. It cannot predict the cumulative
trajectory or guarantee English retention. Check the matched English perplexity for that.
English training samples are used to build memory and for replay only. Validation uses both languages.

Run the algebra tests with `python -m unittest discover -s tests -v`.

### Experiment 7 — which transformer blocks should update together?

Run from the directory with the English checkpoint and data. Only OUT needs to be writable.

```bash
BASE=out/m130_exp1/1_english_wiki/ckpt.pt OUT="$HOME/block-runs" \
  BATCH=16 GRAD_ACCUM=4 COMPILE=1 ./scripts/exp7_blocks.sh
```

The default RUNS order is `alternate random_half reverse half_lr`. Each run starts from the
same English checkpoint and trains on Spanish for one epoch with AdamW. No replay or
covariance penalty is used. Token and position embeddings, the tied vocabulary head and
the final norm stay fixed across all four arms. A block includes attention, MLP and both
internal norms.

- `alternate` updates even-numbered blocks first (numbered from 1), then odd ones.
- `random_half` samples exactly half the blocks without replacement each step using a
  separate seeded generator. Both half schedules require an even depth.
- `reverse` updates one block per optimizer step, cycling from last to first. Each step
  uses a fresh accumulated batch. On a 12-block model each block gets about 1/12 as
  many updates as the all-block control.
- `half_lr` updates every block with peak and minimum rates 3e-4 and 3e-5. The other
  three use 6e-4 and 6e-5.

By default AdamW updates both moments for all blocks once per accumulated batch.
Inactive blocks have learning rate zero, keeping their weights fixed including weight decay.
The active blocks determine the clipping factor and all gradients receive that same factor.
Gradient importance includes all observed gradients. The three new run names end in
`__adamw-moments-every-step`. Pass `--skip_inactive_moments` to reproduce the original
behavior and names, discarding inactive gradients before importance tracking and clipping.
The all-block control is unchanged. Each log.jsonl evaluation records `block_updates`
and AdamW's actual `block_moment_updates` for one representative weight per block.

To run just the three updated schedules, use
`RUNS="alternate random_half reverse" ./scripts/exp7_blocks.sh` with the same environment.

The launcher compares English perplexity at the worst final Spanish perplexity across
successful runs. Set TARGET=12 to check the earlier Spanish benchmark instead. Runs that
miss a fixed target are marked `never`. Repeating a launch skips completed arms.
