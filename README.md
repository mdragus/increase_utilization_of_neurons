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
