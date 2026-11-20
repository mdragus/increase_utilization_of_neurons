"""
Train the small ReLU GPT on one corpus and evaluate it on several.

Phase 1 (train on English from scratch):
  python train.py --data english --eval_data english,code --out_dir out/phase1

Phase 2 (continue on code, watch English perplexity go up = forgetting):
  python train.py --data code --eval_data english,code --init_from out/phase1/ckpt.pt --out_dir out/phase2

At every eval it prints, for each eval corpus: val loss, perplexity, and the fraction of
dead MLP neurons (never fired on that corpus' eval tokens). With >1 eval corpus it also
prints how much the sets of "used" neurons overlap between corpora.
Everything is also appended to <out_dir>/log.jsonl.
"""

import argparse
import json
import math
import os
import time
from contextlib import nullcontext

import numpy as np
import torch

from model import GPT, GPTConfig


def get_args():
    p = argparse.ArgumentParser()
    # data / io
    p.add_argument("--data", required=True, help="corpus to train on (folder under --data_dir)")
    p.add_argument("--eval_data", default=None, help="comma-separated corpora to evaluate on (default: --data)")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="out/run")
    p.add_argument("--init_from", default="scratch", help="'scratch' or path to a ckpt.pt")
    # model (ignored when --init_from is a checkpoint)
    p.add_argument("--n_layer", type=int, default=6)
    p.add_argument("--n_head", type=int, default=6)
    p.add_argument("--n_embd", type=int, default=384)
    p.add_argument("--block_size", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.0)
    # training
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--max_iters", type=int, default=5000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min_lr", type=float, default=1e-4)
    p.add_argument("--warmup_iters", type=int, default=200)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    # eval
    p.add_argument("--eval_interval", type=int, default=250)
    p.add_argument("--eval_iters", type=int, default=50)
    p.add_argument("--used_threshold", type=float, default=0.01,
                   help="a neuron counts as 'used' on a corpus if it fires on > this fraction of tokens")
    # system
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args()


def pick_device(name):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Corpus:
    def __init__(self, data_dir, name):
        path = os.path.join(data_dir, name)
        with open(os.path.join(path, "meta.json")) as f:
            self.meta = json.load(f)
        self.name = name
        self.path = path

    def batch(self, split, batch_size, block_size, device):
        data = np.memmap(os.path.join(self.path, f"{split}.bin"), dtype=np.uint16, mode="r")
        ix = torch.randint(len(data) - block_size - 1, (batch_size,))
        x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix])
        if device == "cuda":
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x.to(device), y.to(device)


@torch.no_grad()
def evaluate(model, corpora, args, device, ctx):
    """Val loss + neuron statistics on every eval corpus."""
    model.eval()
    results, used = {}, {}
    for c in corpora:
        model.set_tracking(True, reset=True)
        losses = torch.zeros(args.eval_iters)
        for k in range(args.eval_iters):
            x, y = c.batch("val", args.batch_size, model.config.block_size, device)
            with ctx:
                _, loss = model(x, y)
            losses[k] = loss.item()
        model.set_tracking(False, reset=False)
        stats = model.neuron_stats()
        loss = losses.mean().item()
        results[c.name] = {
            "loss": loss,
            "ppl": math.exp(loss),
            "dead_frac": [float((s["fire_freq"] == 0).float().mean()) for s in stats],
            "used_frac": [float((s["fire_freq"] > args.used_threshold).float().mean()) for s in stats],
        }
        used[c.name] = [s["fire_freq"] > args.used_threshold for s in stats]
    # overlap (Jaccard) of used-neuron sets between corpora, per layer
    names = list(used)
    overlap = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = used[names[i]], used[names[j]]
            overlap[f"{names[i]}|{names[j]}"] = [
                float((x & y).sum() / max((x | y).sum(), 1)) for x, y in zip(a, b)
            ]
    model.train()
    return results, overlap


@torch.no_grad()
def collect_neuron_stats(model, corpus, args, device, ctx):
    """Firing frequency / mean activation per neuron on a corpus' val set (saved in the ckpt)."""
    model.eval()
    model.set_tracking(True, reset=True)
    for _ in range(args.eval_iters):
        x, _ = corpus.batch("val", args.batch_size, model.config.block_size, device)
        with ctx:
            model(x)
    model.set_tracking(False, reset=False)
    model.train()
    return model.neuron_stats()


def lr_at(it, args):
    if it < args.warmup_iters:
        return args.lr * (it + 1) / args.warmup_iters
    ratio = (it - args.warmup_iters) / max(1, args.max_iters - args.warmup_iters)
    return args.min_lr + 0.5 * (1 + math.cos(math.pi * min(ratio, 1.0))) * (args.lr - args.min_lr)


def fmt_layers(xs):
    return "[" + " ".join(f"{x:.2f}" for x in xs) + "]"


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()

    train_corpus = Corpus(args.data_dir, args.data)
    eval_names = args.eval_data.split(",") if args.eval_data else [args.data]
    eval_corpora = [Corpus(args.data_dir, n) for n in eval_names]
    tok_kinds = {c.meta["tokenizer"] for c in [train_corpus, *eval_corpora]}
    assert len(tok_kinds) == 1, f"all corpora must use the same tokenizer, got {tok_kinds}"

    if args.init_from == "scratch":
        config = GPTConfig(
            block_size=args.block_size, vocab_size=train_corpus.meta["vocab_size"],
            n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout,
        )
        model = GPT(config)
        history = []
    else:
        ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        config = GPTConfig(**ckpt["config"])
        model = GPT(config)
        model.load_state_dict(ckpt["model"])
        history = ckpt.get("history", [])
        print(f"loaded {args.init_from} (trained on {[h['data'] for h in history]})")
    model.to(device)
    print(f"device={device} params={model.get_num_params() / 1e6:.2f}M "
          f"(non-embedding {(model.get_num_params() - model.transformer.wte.weight.numel()) / 1e6:.2f}M)")

    optimizer = model.configure_optimizer(args.weight_decay, args.lr, (0.9, 0.95))
    train_model = torch.compile(model) if args.compile else model

    log_path = os.path.join(args.out_dir, "log.jsonl")
    log_f = open(log_path, "a")

    def run_eval(it):
        results, overlap = evaluate(model, eval_corpora, args, device, ctx)
        for name, r in results.items():
            print(f"  [{name:>8}] loss {r['loss']:.4f} ppl {r['ppl']:8.2f} "
                  f"dead/layer {fmt_layers(r['dead_frac'])} used/layer {fmt_layers(r['used_frac'])}")
        for pair, o in overlap.items():
            print(f"  overlap {pair}: {fmt_layers(o)}")
        log_f.write(json.dumps({"iter": it, "train_data": args.data, "eval": results, "overlap": overlap}) + "\n")
        log_f.flush()

    print(f"iter 0 (before training on {args.data})")
    run_eval(0)

    t0 = time.time()
    for it in range(1, args.max_iters + 1):
        lr = lr_at(it - 1, args)
        for g in optimizer.param_groups:
            g["lr"] = lr
        for _ in range(args.grad_accum):
            x, y = train_corpus.batch("train", args.batch_size, config.block_size, device)
            with ctx:
                _, loss = train_model(x, y)
            (loss / args.grad_accum).backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if it % 50 == 0:
            dt = (time.time() - t0) / 50
            t0 = time.time()
            print(f"iter {it}: train loss {loss.item():.4f} lr {lr:.2e} {dt * 1000:.0f}ms/iter")
        if it % args.eval_interval == 0 or it == args.max_iters:
            print(f"iter {it} eval")
            run_eval(it)

    # save the checkpoint, plus neuron stats on the training corpus (needed later to know
    # which neurons this phase used = which neurons to protect in the next phase)
    stats = collect_neuron_stats(model, train_corpus, args, device, ctx)
    history = history + [{"data": args.data, "iters": args.max_iters, "neuron_stats": stats}]
    torch.save({"model": model.state_dict(), "config": vars(config), "history": history, "args": vars(args)},
               os.path.join(args.out_dir, "ckpt.pt"))
    print(f"saved {os.path.join(args.out_dir, 'ckpt.pt')}")
    log_f.close()


if __name__ == "__main__":
    main()
