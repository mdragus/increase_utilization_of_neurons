"""
Which part of the network causes the forgetting?

Takes the checkpoint before the second phase (BEFORE, e.g. after English) and after it (AFTER,
e.g. after Spanish) and splits the parameters into groups: embeddings/output layer, attention,
layer norms, MLP neurons used by the first phase ("old"), and MLP neurons it did not use ("new").
For each group it measures perplexity on every eval corpus for two hybrid models:

  only_this_changed : BEFORE, with just this group taken from AFTER
                      -> how much forgetting this group causes on its own
  all_but_this      : AFTER, with just this group put back to BEFORE
                      -> what is left if this group had been perfectly protected

  python attribute_forgetting.py --before out/exp1_frozen_half/1_english_wiki/ckpt.pt \\
                                 --after  out/exp1_frozen_half/2_spanish_noloss/ckpt.pt
"""

import argparse
import math
from contextlib import nullcontext
from types import SimpleNamespace

import torch

from model import GPT, GPTConfig
from train import Corpus, pick_device, val_loss

p = argparse.ArgumentParser()
p.add_argument("--before", required=True, help="checkpoint before the second phase")
p.add_argument("--after", required=True, help="checkpoint after the second phase")
p.add_argument("--eval_data", default="english_wiki,spanish")
p.add_argument("--data_dir", default="data")
p.add_argument("--eval_iters", type=int, default=50)
p.add_argument("--batch_size", type=int, default=32)
p.add_argument("--device", default="auto")
args = p.parse_args()

device = pick_device(args.device)
ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
before = torch.load(args.before, map_location="cpu", weights_only=False)
after = torch.load(args.after, map_location="cpu", weights_only=False)
config = GPTConfig(**before["config"])
A, B = before["model"], after["model"]

# MLP neurons the first phase used: importance recorded during that phase
hist = after.get("history") or before.get("history")
imp = hist[0].get("grad_importance") if hist else None
old_masks = []
for l in range(config.n_layer):
    n = A[f"transformer.h.{l}.mlp.c_fc.weight"].shape[0]
    if imp is None:
        old_masks.append(torch.ones(n, dtype=torch.bool))
    else:
        u = imp[l].float()
        old_masks.append(u / u.mean() > 0.01)


def group_of(name):
    if "wte" in name or "wpe" in name or name.startswith("lm_head"):
        return "embeddings + output layer"
    if ".attn." in name:
        return "attention"
    if ".ln_" in name or "ln_f" in name:
        return "layer norms"
    if ".mlp." in name:
        return "mlp"
    raise ValueError(name)


def hybrid(base, other, group):
    """Copy of `base` with `group` taken from `other`."""
    sd = {k: v.clone() for k, v in base.items()}
    for k in sd:
        g = group_of(k)
        if group in ("mlp old neurons", "mlp new neurons") and g == "mlp":
            l = int(k.split(".")[2])
            mask = old_masks[l] if group == "mlp old neurons" else ~old_masks[l]
            if k.endswith("c_proj.weight"):
                sd[k][:, mask] = other[k][:, mask]
            elif "c_fc" in k:
                sd[k][mask] = other[k][mask]
        elif g == group:
            sd[k] = other[k].clone()
    return sd


corpora = [Corpus(args.data_dir, n) for n in args.eval_data.split(",")]
eval_args = SimpleNamespace(eval_iters=args.eval_iters, batch_size=args.batch_size)
model = GPT(config).to(device)


def ppls(sd):
    model.load_state_dict(sd)
    return [math.exp(val_loss(model, c, eval_args, device, ctx)) for c in corpora]


groups = ["embeddings + output layer", "attention", "layer norms", "mlp old neurons", "mlp new neurons"]
n_old = sum(int(m.sum()) for m in old_masks)
n_all = sum(len(m) for m in old_masks)
print(f"MLP neurons used by the first phase: {n_old}/{n_all}")
if n_old == n_all:
    groups.remove("mlp new neurons")

names = [c.name for c in corpora]
hdr = "".join(f"{n + ' ppl':>18}" for n in names)
print(f"\n{'model':<44}{hdr}")
print(f"{'BEFORE (end of first phase)':<44}" + "".join(f"{v:>18.2f}" for v in ppls(A)))
print(f"{'AFTER (end of second phase)':<44}" + "".join(f"{v:>18.2f}" for v in ppls(B)))
print("\nonly this group changed (BEFORE + group from AFTER): how much forgetting it causes alone")
for g in groups:
    print(f"  {g:<42}" + "".join(f"{v:>18.2f}" for v in ppls(hybrid(A, B, g))))
print("\nall but this group changed (AFTER + group restored): what is left if it were protected")
for g in groups:
    print(f"  {g:<42}" + "".join(f"{v:>18.2f}" for v in ppls(hybrid(B, A, g))))
