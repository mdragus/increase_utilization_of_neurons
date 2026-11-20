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
