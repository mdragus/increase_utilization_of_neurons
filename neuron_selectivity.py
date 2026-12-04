"""
Which MLP neurons are language-specific? Classifies every neuron of one or more checkpoints by
how often it fires on two corpora (see train.selectivity): selective for the first corpus,
selective for the second, shared, rarely used, or dead.

  python neuron_selectivity.py out/exp1_frozen_half/1_english_wiki/ckpt.pt \\
                               out/exp1_frozen_half/2_spanish_noloss/ckpt.pt \\
                               out/exp1_frozen_half/2_spanish_loss/ckpt.pt

Neurons the first training phase used ("old") are split out when the checkpoint has that phase's
gradient importance in its history (every checkpoint after the first phase does).
"""

import argparse
from contextlib import nullcontext
from types import SimpleNamespace

import torch

from model import GPT, GPTConfig
from train import SEL_CATEGORIES, Corpus, fmt_layers, pick_device, selectivity, val_loss

p = argparse.ArgumentParser()
p.add_argument("ckpts", nargs="+")
p.add_argument("--eval_data", default="english_wiki,spanish", help="exactly two corpora")
p.add_argument("--data_dir", default="data")
p.add_argument("--eval_iters", type=int, default=50)
p.add_argument("--batch_size", type=int, default=32)
p.add_argument("--used_threshold", type=float, default=0.01)
p.add_argument("--ratio", type=float, default=10.0, help="firing-rate ratio that counts as selective")
p.add_argument("--device", default="auto")
args = p.parse_args()

device = pick_device(args.device)
ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
names = args.eval_data.split(",")
assert len(names) == 2, "--eval_data needs exactly two corpora"
corpora = [Corpus(args.data_dir, n) for n in names]
eval_args = SimpleNamespace(eval_iters=args.eval_iters, batch_size=args.batch_size)

summary = []
for path in args.ckpts:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    fire = []
    for c in corpora:
        val_loss(model, c, eval_args, device, ctx, track=True)
        fire.append([s["fire_freq"] for s in model.neuron_stats()])
    masks = None
    hist = ckpt.get("history") or []
    if len(hist) >= 2 and "grad_importance" in hist[0]:  # old = used by the first phase
        masks = []
        for u in hist[0]["grad_importance"]:
            u = u.float()
            masks.append((u / u.mean() if u.mean() > 0 else u) > 0.01)
    sel = selectivity(fire[0], fire[1], names[0], names[1], args.used_threshold, args.ratio, masks)

    print(f"\n=== {path}")
    labels = {"selective_a": f"{names[0]}-selective", "selective_b": f"{names[1]}-selective",
              "shared": "shared", "rare": "rare", "dead": "dead"}
    for part in ("all", "old", "new"):
        if part in sel:
            desc = {"all": "", "old": " (used by the first phase)", "new": " (not used by the first phase)"}[part]
            print(f"  {part} neurons{desc}")
            for k in SEL_CATEGORIES:
                print(f"    {labels[k]:<24} {fmt_layers(sel[part][k])}")
    summary.append((path, {k: sum(v) / len(v) for k, v in sel["all"].items()}))

if len(summary) > 1:
    print(f"\naverage over layers (all neurons):")
    heads = {"selective_a": f"{names[0][:10]}-sel", "selective_b": f"{names[1][:10]}-sel"}
    print(f"{'checkpoint':<60}" + "".join(f"{heads.get(k, k):>16}" for k in SEL_CATEGORIES))
    for path, avg in summary:
        print(f"{path[-60:]:<60}" + "".join(f"{100 * avg[k]:>15.1f}%" for k in SEL_CATEGORIES))
