"""
Does the model use its domain tag? Scores every corpus with every tag.

  python eval_tags.py --ckpt out/exp/net2_2_unfrozen/ckpt.pt --eval_data english,code

Prints a table: rows = corpus being scored, columns = tag put at position 0. If the model uses
the tag, each corpus has clearly the lowest perplexity with its own tag.
"""

import argparse
import math

import torch

from model import GPT, GPTConfig
from train import Corpus, pick_device

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--eval_data", default="english,code")
p.add_argument("--data_dir", default="data")
p.add_argument("--eval_iters", type=int, default=40)
p.add_argument("--batch_size", type=int, default=32)
p.add_argument("--device", default="auto")
args = p.parse_args()

device = pick_device(args.device)
ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
tags = ckpt.get("domain_tags")
assert tags, "this checkpoint was not trained with --domain_tags"
model = GPT(GPTConfig(**ckpt["config"])).to(device).eval()
model.load_state_dict(ckpt["model"])
corpora = [Corpus(args.data_dir, n) for n in args.eval_data.split(",")]
base = 50257 if corpora[0].meta["tokenizer"] == "gpt2" else 256


@torch.no_grad()
def ppl(corpus, tag_id):
    corpus.tag_id = tag_id
    g = torch.Generator().manual_seed(0)
    losses = []
    for _ in range(args.eval_iters):
        x, y = corpus.batch("val", args.batch_size, model.config.block_size, device, generator=g)
        _, loss = model(x, y)
        losses.append(loss.item())
    return math.exp(sum(losses) / len(losses))


print(f"{'scored corpus':<14}" + "".join(f"{'<' + t + '>':>14}" for t in tags))
for c in corpora:
    print(f"{c.name:<14}" + "".join(f"{ppl(c, base + i):>14.2f}" for i in range(len(tags))))
