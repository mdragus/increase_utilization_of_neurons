"""
Compute a trained model's "memory" of a task: which units and directions that task relies on.
Runs the checkpoint on --batches batches of --data (no training) and averages over them:

  importance : squared gradient per unit (MLP neuron, attention head, token row, position row),
               used by  train.py --protect anchor --protect_units mlp,attn,emb --importance_from <file>
  stats      : G G^T and G^T G for every hidden matrix (Q, K, V, attention output, MLP in / out),
               used by  train.py --optimizer shampoo --memory <file> --memory_weight X

  python compute_memory.py --ckpt out/exp1_frozen_half/1_english_wiki/ckpt.pt --data english_wiki \\
                           --out out/exp1_frozen_half/1_english_wiki/memory.pt

The stats are full matrices (4096 x 4096 for the MLP's neuron side), so the file is ~1 GB for the
default 4090 model; --no_stats skips them (importance only, a few MB).
"""

import argparse
from contextlib import nullcontext

import torch

from model import GPT, GPTConfig
from optim import get_block, matrix_blocks
from protection import build_units
from train import Corpus, pick_device

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--data", required=True, help="the task to remember, e.g. english_wiki")
p.add_argument("--data_dir", default="data")
p.add_argument("--out", required=True)
p.add_argument("--batches", type=int, default=200)
p.add_argument("--batch_size", type=int, default=32)
p.add_argument("--no_stats", action="store_true", help="only per-unit importance, no Shampoo matrices")
p.add_argument("--act_cov", action="store_true",
               help="forward-only activation second moments, stored as reusable eigenpairs instead of gradient stats")
p.add_argument("--fisher", action="store_true",
               help="also save the per-weight Fisher (mean squared gradient) for train.py --protect ewc")
p.add_argument("--keep_frozen_importance", action="store_true",
               help="keep the importance of MLP neurons / heads that were frozen while the checkpoint was "
                    "trained (default: set it to 0, so they count as free capacity for the next task)")
p.add_argument("--device", default="auto")
args = p.parse_args()

device = pick_device(args.device)
if device == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()

ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
model = GPT(GPTConfig(**ckpt["config"]))
model.load_state_dict(ckpt["model"])
model.to(device).train()
corpus = Corpus(args.data_dir, args.data)
if ckpt.get("domain_tags"):
    base = 50257 if corpus.meta["tokenizer"] == "gpt2" else 256
    corpus.tag_id = base + ckpt["domain_tags"].index(args.data)

if args.act_cov:
    from activation_cov import collect, fingerprint

    if args.fisher or args.batches < 1 or args.batch_size < 1:
        p.error("--act_cov needs positive batches and batch size, and is separate from --fisher")
    if ckpt.get("tokenizer", corpus.meta["tokenizer"]) != corpus.meta["tokenizer"]:
        p.error("checkpoint and activation corpus need the same tokenizer")
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    generator = torch.Generator().manual_seed(1)

    def batches():
        for i in range(args.batches):
            yield corpus.batch("train", args.batch_size, model.config.block_size, device, generator)[0]
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{args.batches} activation batches")

    cov = collect(model, batches())
    torch.save({"act_cov": cov, "sha256": fingerprint(args.ckpt), "source_ckpt": args.ckpt,
                "data": args.data, "batches": args.batches, "batch_size": args.batch_size}, args.out)
    print(f"saved activation spectra to {args.out}")
    raise SystemExit(0)

groups = build_units(model, "mlp,attn,emb")
blocks = [] if args.no_stats else matrix_blocks(model)
importance = {g.key: torch.zeros(g.n_units, device=device) for g in groups}
stats = {}
fisher = {n: torch.zeros_like(prm, dtype=torch.float32) for n, prm in model.named_parameters()} if args.fisher else {}
g_gen = torch.Generator().manual_seed(1)
for i in range(args.batches):
    x, y = corpus.batch("train", args.batch_size, model.config.block_size, device, generator=g_gen)
    model.zero_grad(set_to_none=True)
    with ctx:
        _, loss = model(x, y)
    loss.backward()
    with torch.no_grad():
        for g in groups:
            importance[g.key] += g.per_unit(lambda p: None if p.grad is None else p.grad.pow(2))
        for n, prm in model.named_parameters():
            if n in fisher and prm.grad is not None:
                fisher[n] += prm.grad.float().pow(2)
        for name, prm, sl in blocks:
            gr = get_block(prm.grad, sl).float()
            if name not in stats:
                stats[name] = {"L": torch.zeros(gr.shape[0], gr.shape[0], device=device),
                               "R": torch.zeros(gr.shape[1], gr.shape[1], device=device)}
            stats[name]["L"] += gr @ gr.T
            stats[name]["R"] += gr.T @ gr
    if (i + 1) % 50 == 0:
        print(f"{i + 1}/{args.batches} batches, loss {loss.item():.3f}")

# units frozen during the checkpoint's own training never learned the task: mark them free
ck_args = ckpt.get("args") or {}
if not args.keep_frozen_importance:
    from neuron_control import parse_range
    for key, spec_name, n in (("mlp", "freeze_neurons", model.mlps[0].n_neurons),
                              ("attn", "freeze_heads", model.config.n_head)):
        spec = ck_args.get(spec_name)
        if spec:
            lo, hi = parse_range(spec, n)
            for k in importance:
                if k.startswith(key + "."):
                    importance[k][lo:hi] = 0
            print(f"{spec_name}={spec}: importance of {key} units {lo}:{hi} set to 0 in every layer")

out = {
    "importance": {k: (v / args.batches).cpu() for k, v in importance.items()},
    "stats": {k: {s: (m / args.batches).cpu() for s, m in v.items()} for k, v in stats.items()},
    "fisher": {k: (v / args.batches).cpu() for k, v in fisher.items()},
    "source_ckpt": args.ckpt, "data": args.data, "batches": args.batches,
}
torch.save(out, args.out)
size = sum(m.numel() * 4 for v in out["stats"].values() for m in v.values()) / 1e6
print(f"saved {args.out}: importance for {list(out['importance'])[:3]}... ({len(out['importance'])} groups), "
      f"stats for {len(out['stats'])} matrices ({size:.0f} MB)")
