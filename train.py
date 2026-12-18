"""
Train the small ReLU GPT on one corpus and evaluate it on several.

Basic two-phase run:
  python train.py --data english --eval_data english,code --out_dir out/phase1
  python train.py --data code --eval_data english,code --init_from out/phase1/ckpt.pt --out_dir out/phase2

Neuron options (see neuron_control.py and run_experiment.sh):
  --mlp_hidden N              MLP neurons per layer (default 4 * n_embd)
  --freeze_neurons 0.5:1.0    freeze this fraction-range of neurons in every MLP for this phase
  --freeze_heads 0.8:1.0      freeze this fraction-range of attention heads in every layer for this phase
  --zero_frozen_out           (from scratch) start the frozen neurons'/heads' output weights at 0
  --freeze_shared             freeze everything except the MLPs (attention, embeddings, norms)
  --protect anchor|scale --protect_lambda X
                              protect units that received gradient in earlier phases
  --protect cov_step|cov_cumulative|cov_hard|cov_probe --importance_from <act_cov.pt>
                              filter optimizer steps, or measure retention on plain steps
  --protect_units mlp,attn,emb  which units the anchor covers (default mlp); attn/emb need
                              --importance_from <memory.pt> from compute_memory.py
  --optimizer adamw|muon|shampoo  optimizer for the hidden matrices (others always AdamW)
  --memory <memory.pt> --memory_weight X
                              Shampoo only: start with the earlier task's gradient statistics
  --stop_at_loss X            stop as soon as val loss on --data is <= X
  --domain_tags               put a domain token (<english>, <code>, ...) at position 0 of every
                              training and eval window; the token list is kept in the checkpoint

At every eval it prints, for each eval corpus: val loss, perplexity, and per layer the fraction
of dead MLP neurons (never fired) and used ones (fire on > --used_threshold of tokens). With
an earlier phase in the checkpoint it also prints the share of this phase's gradient that went
into neurons the earlier phases used ("old-neuron grad share").
Everything is appended to <out_dir>/log.jsonl; the final eval is also written to final.json.
"""

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext

import numpy as np
import torch

from model import GPT, GPTConfig
from neuron_control import NeuronControl
from optim import build_optimizers
from protection import EWC, HeadFreeze, UnitAnchor, UsagePenalty, build_units


class BlockSchedule:
    """Update selected transformer blocks after a full accumulated backward pass."""

    modes = ("alternate", "random_half", "reverse", "all_blocks")

    def __init__(self, model, mode, seed):
        self.blocks = list(model.transformer.h)
        self.depth = len(self.blocks)
        if mode not in self.modes:
            raise ValueError(f"unknown block schedule: {mode}")
        if mode in ("alternate", "random_half") and self.depth % 2:
            raise ValueError("half-block schedules need an even number of layers")
        self.mode = mode
        self.rng = random.Random(seed)  # independent of data sampling and dropout
        self.counts = [0] * self.depth
        # wte is also the output head. Keep all non-block parameters fixed in every arm.
        for module in (model.transformer.wte, model.transformer.wpe, model.transformer.ln_f):
            module.requires_grad_(False)

    def split_groups(self, opt):
        """Split AdamW groups by block before the first step, keeping each decay policy."""
        owners = {p: i for i, block in enumerate(self.blocks) for p in block.parameters()}
        groups = []
        for group in opt.param_groups:
            by_block = {}
            for p in group["params"]:
                by_block.setdefault(owners[p], []).append(p)
            for i, params in by_block.items():
                groups.append(dict(group, params=params, block_index=i))
        opt.param_groups[:] = groups

    def select(self, step):
        """One-based steps. Sample once per accumulated batch."""
        if self.mode == "alternate":
            active = range(step % 2, self.depth, 2)  # freeze odd-numbered blocks first
        elif self.mode == "random_half":
            active = self.rng.sample(range(self.depth), self.depth // 2)
        elif self.mode == "reverse":
            active = [(-step) % self.depth]
        else:
            active = range(self.depth)
        for i in active:
            self.counts[i] += 1
        return active

    def mask(self, step):
        """Original experiment: discard inactive gradients and pause their AdamW state."""
        active = self.select(step)
        for i, block in enumerate(self.blocks):
            if i not in active:
                block.zero_grad(set_to_none=True)

    def prepare_step(self, opt, step, lr, grad_clip):
        """Advance all AdamW moments. Zero LR also disables decoupled decay."""
        active = self.select(step)
        for group in opt.param_groups:
            group["lr"] = lr if group["block_index"] in active else 0.0
        if grad_clip > 0:
            # Match the diagnostic: keep the old active-only norm, applying the
            # same scale to the other gradients before AdamW observes them.
            params = (p for i in active for p in self.blocks[i].parameters())
            norm = torch.nn.utils.clip_grad_norm_(params, grad_clip)
            factor = (grad_clip / (norm + 1e-6)).clamp(max=1.)
            for i, block in enumerate(self.blocks):
                if i not in active:
                    for p in block.parameters():
                        if p.grad is not None:
                            p.grad.mul_(factor)


def get_args():
    p = argparse.ArgumentParser()
    # data / io
    p.add_argument("--data", required=True, help="corpus to train on (folder under --data_dir)")
    p.add_argument("--eval_data", default=None, help="comma-separated corpora to evaluate on (default: --data)")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="out/run")
    p.add_argument("--metrics_only", action="store_true", help="save eval logs and final.json, skip ckpt.pt")
    p.add_argument("--init_from", default="scratch", help="'scratch' or path to a ckpt.pt")
    # model (ignored when --init_from is a checkpoint)
    p.add_argument("--n_layer", type=int, default=6)
    p.add_argument("--n_head", type=int, default=6)
    p.add_argument("--n_embd", type=int, default=384)
    p.add_argument("--mlp_hidden", type=int, default=None, help="MLP neurons per layer (default 4*n_embd)")
    p.add_argument("--block_size", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.0)
    # neuron control
    p.add_argument("--freeze_neurons", default=None, help="fraction range of MLP neurons to freeze, e.g. 0.5:1.0")
    p.add_argument("--freeze_heads", default=None, help="fraction range of attention heads to freeze, e.g. 0.8:1.0")
    p.add_argument("--zero_frozen_out", action="store_true", help="start frozen neurons'/heads' output weights at 0")
    p.add_argument("--freeze_shared", action="store_true", help="freeze all non-MLP parameters")
    p.add_argument("--block_schedule", choices=BlockSchedule.modes,
                   help="update selected whole blocks only, fixing embeddings, head and final norm")
    p.add_argument("--skip_inactive_moments", action="store_true",
                   help="reproduce the original block runs by pausing inactive AdamW state")
    p.add_argument("--protect", default="none", choices=["none", "anchor", "scale", "ewc",
                                                         "cov_step", "cov_cumulative", "cov_hard", "cov_probe"],
                   help="anchor: per-unit loss (--importance_from); ewc: per-weight loss (--importance_from "
                        "a compute_memory.py --fisher file); scale: smaller updates for used MLP neurons")
    p.add_argument("--protect_lambda", type=float, default=0.0)
    for kind in ("mlp", "attn", "emb"):
        p.add_argument(f"--protect_lambda_{kind}", type=float, default=None,
                       help=f"anchor strength for {kind} units (default: --protect_lambda)")
    p.add_argument("--protect_units", help="default mlp for anchor, mlp,attn,emb for covariance")
    p.add_argument("--cov_raw", action="store_true", help="skip mean-eigenvalue normalization")
    p.add_argument("--cov_threshold", type=float, default=1e-5, help="cov_hard keeps eigenvalues <= this")
    p.add_argument("--cov_probe_lambdas", nargs="+", type=float, default=[0.1, 1, 10, 100, 1000])
    p.add_argument("--uniform_importance", action="store_true",
                   help="anchor control: give every unit the same importance (plain L2 pull to the start)")
    p.add_argument("--importance_from", default=None,
                   help="compute_memory.py output (--act_cov for covariance, --fisher for EWC)")
    p.add_argument("--usage_lambda", type=float, default=0.0,
                   help="protection 2: cost of activating an MLP neuron, proportional to the gradient it "
                        "has accumulated (earlier phases + this one); 0 = off")
    p.add_argument("--usage_no_accumulate", action="store_true",
                   help="protection 2: costs from earlier phases only, not updated during this phase")
    p.add_argument("--replay_data", default=None, help="mix rows of this corpus into every batch (replay)")
    p.add_argument("--replay_frac", type=float, default=0.05, help="share of each batch taken from --replay_data")
    p.add_argument("--optimizer", default="adamw", choices=["adamw", "muon", "shampoo"])
    p.add_argument("--precond_every", type=int, default=100, help="Shampoo: recompute inverse roots every N steps")
    p.add_argument("--shampoo_root", type=int, default=4,
                   help="Shampoo: precondition with L^(-1/root) and R^(-1/root); 4 is standard, 2 is stronger")
    p.add_argument("--memory", default=None, help="Shampoo: memory.pt whose matrix stats seed the preconditioner")
    p.add_argument("--memory_weight", type=float, default=0.0,
                   help="Shampoo: weight of the earlier task's statistics vs this task's (shapes normalized)")
    p.add_argument("--domain_tags", action="store_true",
                   help="prepend a per-corpus domain token to every window (must be used in every phase)")
    # training
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--max_iters", type=int, default=5000)
    p.add_argument("--epochs", type=float, default=None,
                   help="train for this many passes over --data's train tokens (overrides --max_iters)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min_lr", type=float, default=1e-4)
    p.add_argument("--warmup_iters", type=int, default=200)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--stop_at_loss", type=float, default=None, help="stop when val loss on --data <= this")
    p.add_argument("--stop_check_interval", type=int, default=50)
    # eval
    p.add_argument("--eval_interval", type=int, default=250)
    p.add_argument("--eval_iters", type=int, default=50)
    p.add_argument("--final_eval_iters", type=int, default=None,
                   help="batches for the final eval (default: --eval_iters); more = more precise")
    p.add_argument("--used_threshold", type=float, default=0.01,
                   help="a neuron counts as 'used' on a corpus if it fires on > this fraction of tokens")
    p.add_argument("--selectivity_ratio", type=float, default=10.0,
                   help="a used neuron is selective for a corpus if it fires this many times more often on it")
    # system
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()
    if args.skip_inactive_moments and not args.block_schedule:
        p.error("--skip_inactive_moments requires --block_schedule")
    if args.block_schedule and (args.protect != "none" or args.freeze_shared or args.freeze_neurons
                                or args.freeze_heads or args.usage_lambda or args.optimizer != "adamw"):
        p.error("block schedules require AdamW without additional protection or partial freezes")
    cov = args.protect.startswith("cov_")
    if args.protect_units is None:
        args.protect_units = "mlp,attn,emb" if cov else "mlp"
    if cov and (args.freeze_neurons or args.freeze_heads):
        p.error("partial freezing conflicts with mixing update columns in covariance protection")
    if args.protect == "cov_probe" and (args.max_iters < 1 or args.epochs is not None):
        p.error("use a positive --max_iters without --epochs for cov_probe")
    if cov and (args.uniform_importance or any(getattr(args, f"protect_lambda_{k}") is not None
                                              for k in ("mlp", "attn", "emb"))):
        p.error("uniform importance and per-kind lambdas apply only to anchor")
    return args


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
        self.tag_id = None  # domain token id, set when --domain_tags is used

    def batch(self, split, batch_size, block_size, device, generator=None):
        data = np.memmap(os.path.join(self.path, f"{split}.bin"), dtype=np.uint16, mode="r")
        t = block_size if self.tag_id is None else block_size - 1  # leave room for the tag
        ix = torch.randint(len(data) - t - 1, (batch_size,), generator=generator)
        x = torch.stack([torch.from_numpy(data[i : i + t].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + t].astype(np.int64)) for i in ix])
        if self.tag_id is not None:
            # x = [<tag>, d0 .. d_{t-1}],  y = [d0 .. d_t]: the tag predicts the first token
            x = torch.cat([torch.full((batch_size, 1), self.tag_id, dtype=torch.long), x], dim=1)
            y = torch.cat([x[:, 1:2], y], dim=1)
        if device == "cuda":
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x.to(device), y.to(device)


@torch.no_grad()
def val_loss(model, corpus, args, device, ctx, track=False):
    """Mean val loss over args.eval_iters batches. A fixed seed makes every call use the same
    batches, so losses are comparable across steps and runs (important for --stop_at_loss)."""
    model.eval()
    if track:
        model.set_tracking(True, reset=True)
    g = torch.Generator().manual_seed(0)
    losses = []
    for _ in range(args.eval_iters):
        x, y = corpus.batch("val", args.batch_size, model.config.block_size, device, generator=g)
        with ctx:
            _, loss = model(x, y)
        losses.append(loss.item())
    if track:
        model.set_tracking(False, reset=False)
    model.train()
    return sum(losses) / len(losses)


def evaluate(model, corpora, args, device, ctx, control=None):
    """Val loss + neuron statistics on every eval corpus. With an earlier phase, dead/used
    fractions are also split into neurons that phase used ("old") and the rest ("new")."""
    results = {}
    fire = {}  # corpus -> per-layer firing frequency of every neuron, for selectivity()
    for c in corpora:
        loss = val_loss(model, c, args, device, ctx, track=True)
        stats = model.neuron_stats()
        fire[c.name] = [s["fire_freq"] for s in stats]
        r = {
            "loss": loss,
            "ppl": math.exp(loss),
            "dead_frac": [float((s["fire_freq"] == 0).float().mean()) for s in stats],
            "used_frac": [float((s["fire_freq"] > args.used_threshold).float().mean()) for s in stats],
        }
        if control is not None and control.prior is not None:
            for part in ("old", "new"):
                fr_dead, fr_used = [], []
                for l, s in enumerate(stats):
                    m = control.old_mask(l)
                    m = m if part == "old" else ~m
                    f = s["fire_freq"][m]
                    fr_dead.append(float((f == 0).float().mean()) if len(f) else 0.0)
                    fr_used.append(float((f > args.used_threshold).float().mean()) if len(f) else 0.0)
                r[f"dead_frac_{part}"], r[f"used_frac_{part}"] = fr_dead, fr_used
        results[c.name] = r
    sel = None
    if len(corpora) >= 2:
        a, b = corpora[0].name, corpora[1].name
        masks = None
        if control is not None and control.prior is not None:
            masks = [control.old_mask(l) for l in range(len(fire[a]))]
        sel = selectivity(fire[a], fire[b], a, b, args.used_threshold, args.selectivity_ratio, masks)
    return results, sel


SEL_CATEGORIES = ("selective_a", "selective_b", "shared", "rare", "dead")


def selectivity(freq_a, freq_b, a, b, used_threshold=0.01, ratio=10.0, old_masks=None):
    """Classify every MLP neuron by how often it fires on corpus a vs corpus b. Per layer, fractions of:
      selective_a : used on a (fires on > used_threshold of a's tokens) and fires >= ratio x more often on a
      selective_b : the same for b
      shared      : used on at least one corpus, firing rates within a factor of `ratio`
      rare        : fires somewhere, but on <= used_threshold of the tokens of both corpora
      dead        : never fires on either corpus
    With old_masks (neurons an earlier phase used), also the same fractions within old and new neurons."""
    out = {"a": a, "b": b, "ratio": ratio}
    parts = {"all": None}
    if old_masks is not None:
        parts.update({"old": old_masks, "new": [~m for m in old_masks]})
    for part, masks in parts.items():
        res = {k: [] for k in SEL_CATEGORIES}
        for l, (fa, fb) in enumerate(zip(freq_a, freq_b)):
            if masks is not None:
                fa, fb = fa[masks[l]], fb[masks[l]]
            n = max(len(fa), 1)
            dead = (fa == 0) & (fb == 0)
            used = (fa > used_threshold) | (fb > used_threshold)
            sel_a = used & (fa >= ratio * fb) & (fa > used_threshold)
            sel_b = used & (fb >= ratio * fa) & (fb > used_threshold)
            cats = {"selective_a": sel_a, "selective_b": sel_b, "shared": used & ~sel_a & ~sel_b,
                    "rare": ~used & ~dead, "dead": dead}
            for k, m in cats.items():
                res[k].append(float(m.sum()) / n)
        out[part] = res
    return out


def print_selectivity(sel, indent="  "):
    labels = {"selective_a": f"{sel['a']}-selective", "selective_b": f"{sel['b']}-selective",
              "shared": "shared", "rare": "rare", "dead": "dead"}
    print(f"{indent}neurons/layer by firing rate ({sel['a']} vs {sel['b']}, >= {sel['ratio']:g}x = selective):")
    for part in ("all", "old", "new"):
        if part not in sel:
            continue
        head = {"all": "all neurons", "old": "old neurons", "new": "new neurons"}[part]
        print(f"{indent}  {head}")
        for k in SEL_CATEGORIES:
            print(f"{indent}    {labels[k]:<24} {fmt_layers(sel[part][k])}")


def lr_at(it, args):
    if it < args.warmup_iters:
        return args.lr * (it + 1) / args.warmup_iters
    ratio = (it - args.warmup_iters) / max(1, args.max_iters - args.warmup_iters)
    return args.min_lr + 0.5 * (1 + math.cos(math.pi * min(ratio, 1.0))) * (args.lr - args.min_lr)


def fmt_layers(xs):
    return "[" + " ".join(f"{x:.2f}" for x in xs) + "]"


def main():
    args = get_args()
    is_cov = args.protect.startswith("cov_")
    probe = args.protect == "cov_probe"
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    if device == "cuda":
        # Keep post-step projections in FP32, especially for cumulative displacement.
        torch.backends.cuda.matmul.allow_tf32 = not is_cov
        torch.backends.cudnn.allow_tf32 = True
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()

    train_corpus = Corpus(args.data_dir, args.data)
    eval_names = args.eval_data.split(",") if args.eval_data else [args.data]
    eval_corpora = [Corpus(args.data_dir, n) for n in eval_names]
    tok_kinds = {c.meta["tokenizer"] for c in [train_corpus, *eval_corpora]}
    assert len(tok_kinds) == 1, f"all corpora must use the same tokenizer, got {tok_kinds}"

    # domain tags: token ids right after the tokenizer's real vocabulary
    # (GPT-2: 50257.. which fits in the padded 50304; bytes: 256..)
    ckpt = None if args.init_from == "scratch" else torch.load(args.init_from, map_location="cpu", weights_only=False)
    prev_tags = (ckpt or {}).get("domain_tags")
    if args.domain_tags != bool(prev_tags) and ckpt is not None:
        raise ValueError("--domain_tags must be used in every phase or in none")
    tags = None
    vocab_size = train_corpus.meta["vocab_size"]
    if args.domain_tags:
        tags = list(prev_tags or [])
        for c in [train_corpus, *eval_corpora]:
            if c.name not in tags:
                tags.append(c.name)
        base = 50257 if train_corpus.meta["tokenizer"] == "gpt2" else 256
        for c in [train_corpus, *eval_corpora]:
            c.tag_id = base + tags.index(c.name)
        vocab_size = max(vocab_size, -(-(base + 16) // 64) * 64)  # room for 16 tags, multiple of 64
        print("domain tags: " + ", ".join(f"<{n}>={base + i}" for i, n in enumerate(tags)))

    if args.init_from == "scratch":
        config = GPTConfig(
            block_size=args.block_size, vocab_size=vocab_size,
            n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd,
            mlp_hidden=args.mlp_hidden, dropout=args.dropout,
        )
        model = GPT(config)
        history = []
    else:
        config = GPTConfig(**ckpt["config"])
        if is_cov and ckpt.get("tokenizer", train_corpus.meta["tokenizer"]) != train_corpus.meta["tokenizer"]:
            raise ValueError("covariance checkpoint and training corpus need the same tokenizer")
        model = GPT(config)
        model.load_state_dict(ckpt["model"])
        history = ckpt.get("history", [])
        if tags:
            assert base + len(tags) <= config.vocab_size, "too many domain tags for this checkpoint"
        print(f"loaded {args.init_from} (earlier phases: {[h['data'] for h in history]})")
    model.to(device)

    schedule = BlockSchedule(model, args.block_schedule, args.seed) if args.block_schedule else None
    continuous = schedule is not None and not args.skip_inactive_moments and schedule.mode != "all_blocks"
    if schedule:
        print(f"block schedule={schedule.mode}, embeddings, output head and final norm fixed")
        if continuous:
            print("AdamW moments updated on every accumulated batch for all blocks")

    if args.freeze_shared:
        for name, p in model.named_parameters():
            if ".mlp." not in name:
                p.requires_grad_(False)

    # importance from all earlier phases = which neurons already had gradient pushed through them
    prior = None
    if history and "grad_importance" in history[-1]:
        prior = [sum(h["grad_importance"][i] for h in history) for i in range(config.n_layer)]
    control = NeuronControl(model, freeze=args.freeze_neurons, prior_importance=prior,
                            protect="scale" if args.protect == "scale" else "none", lam=args.protect_lambda)
    anchor = None
    projection = None
    if is_cov:
        from activation_cov import CovProbe, CovProtection, load_cov

        cov = load_cov(args.importance_from, args.init_from)
        if probe:
            projection = CovProbe(model, cov, args.protect_units, args.cov_probe_lambdas,
                                  args.cov_threshold, args.cov_raw)
        else:
            projection = CovProtection(model, cov, args.protect_units, args.protect, args.protect_lambda,
                                       args.cov_threshold, args.cov_raw)
        del cov
        print(f"activation covariance: raw={args.cov_raw}, hard cutoff={args.cov_threshold}")
    if args.protect == "anchor":
        if args.importance_from:
            importance = torch.load(args.importance_from, map_location="cpu", weights_only=False)["importance"]
        else:
            assert set(args.protect_units.split(",")) == {"mlp"}, \
                "attn/emb protection needs --importance_from (run compute_memory.py)"
            assert prior is not None, "--protect anchor needs a checkpoint with importance from an earlier phase"
            importance = {f"mlp.h{l}": u for l, u in enumerate(prior)}
        units = build_units(model, args.protect_units)
        if args.uniform_importance:  # same pull on every unit: tests whether the importance matters
            importance = {g.key: torch.ones(g.n_units) for g in units if g.key in importance}
            print("anchor: uniform importance (control run)")
        anchor = UnitAnchor(units, importance, args.protect_lambda,
                            {k: getattr(args, f"protect_lambda_{k}") for k in ("mlp", "attn", "emb")})
    if args.protect == "ewc":
        assert args.importance_from, "--protect ewc needs --importance_from (compute_memory.py --fisher)"
        fisher = torch.load(args.importance_from, map_location="cpu", weights_only=False).get("fisher")
        assert fisher, f"{args.importance_from} has no Fisher: make it with compute_memory.py --fisher"
        anchor = EWC(model, fisher, args.protect_lambda)
    head_freeze = HeadFreeze(model, args.freeze_heads) if args.freeze_heads else None
    usage = None
    if args.usage_lambda > 0:
        usage = UsagePenalty(model, control, prior, args.usage_lambda, not args.usage_no_accumulate)
        print(f"usage cost (protection 2): lambda={args.usage_lambda}, "
              f"{'earlier phases' if prior else 'no earlier phase'}"
              f"{' + accumulated during this phase' if usage.accumulate else ' only'}")
    replay, n_replay = None, 0
    if args.replay_data:
        replay = Corpus(args.data_dir, args.replay_data)
        replay.tag_id = getattr(next((c for c in eval_corpora if c.name == args.replay_data), None), "tag_id", None)
        n_replay = max(1, round(args.replay_frac * args.batch_size))
        print(f"replay: {n_replay} of {args.batch_size} rows per batch from {args.replay_data} "
              f"({100 * n_replay / args.batch_size:.1f}%)")
    memory = None
    if args.memory:
        assert args.optimizer == "shampoo", "--memory is for --optimizer shampoo"
        memory = torch.load(args.memory, map_location="cpu", weights_only=False)["stats"]
        assert memory, f"{args.memory} has no matrix stats (was it made with --no_stats?)"
    if args.zero_frozen_out:
        assert args.init_from == "scratch" and (args.freeze_neurons or args.freeze_heads), \
            "--zero_frozen_out needs scratch + --freeze_neurons or --freeze_heads"
        if args.freeze_neurons:
            control.zero_frozen_outputs()
        if head_freeze is not None:
            head_freeze.zero_outputs()

    n_mlp = model.mlps[0].n_neurons
    print(f"device={device} params={model.get_num_params() / 1e6:.2f}M "
          f"(non-embedding {(model.get_num_params() - model.transformer.wte.weight.numel()) / 1e6:.2f}M) "
          f"mlp neurons/layer={n_mlp} frozen={int(control.frozen.sum())} "
          + (f"frozen heads/layer={len(head_freeze.heads)}/{config.n_head} " if head_freeze else "") +
          f"trainable={sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}M "
          f"protect={args.protect}(lambda={args.protect_lambda}, units={'weights' if args.protect == 'ewc' else args.protect_units}) "
          f"optimizer={args.optimizer}" + (f" memory_weight={args.memory_weight}" if memory else ""))

    if args.epochs is not None:
        tokens_per_iter = args.batch_size * config.block_size * args.grad_accum
        args.max_iters = max(1, math.ceil(args.epochs * train_corpus.meta["train_tokens"] / tokens_per_iter))
        print(f"{args.epochs} epochs of {train_corpus.meta['train_tokens']:,} tokens = {args.max_iters} iters "
              f"({tokens_per_iter:,} tokens/iter)")

    optimizers = build_optimizers(model, args.optimizer, args.lr, args.weight_decay, memory=memory,
                                  memory_weight=args.memory_weight, precond_every=args.precond_every,
                                  shampoo_root=args.shampoo_root)
    if continuous:
        schedule.split_groups(optimizers[0])
    train_model = torch.compile(model) if args.compile else model

    log_f = None if probe else open(os.path.join(args.out_dir, "log.jsonl"), "a")

    def run_eval(it, extra=None):
        results, sel = evaluate(model, eval_corpora, args, device, ctx, control)
        for name, r in results.items():
            print(f"  [{name:>8}] loss {r['loss']:.4f} ppl {r['ppl']:8.2f} "
                  f"dead/layer {fmt_layers(r['dead_frac'])} used/layer {fmt_layers(r['used_frac'])}")
            if "dead_frac_old" in r:
                print(f"  {'':>10} dead/layer old neurons {fmt_layers(r['dead_frac_old'])} "
                      f"new neurons {fmt_layers(r['dead_frac_new'])}")
        if sel is not None:
            print_selectivity(sel)
        share = control.old_grad_share() if it > 0 else None
        if share is not None:
            print(f"  old-neuron grad share/layer {fmt_layers(share)}")
        rec = {"iter": it, "train_data": args.data, "eval": results, "selectivity": sel,
               "old_grad_share": share, **(extra or {})}
        if schedule:
            rec["block_updates"] = schedule.counts
            rec["block_moment_updates"] = [
                int(optimizers[0].state.get(block.mlp.c_proj.weight, {}).get("step", 0))
                for block in schedule.blocks
            ]
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        return results

    if not probe:
        print(f"iter 0 (before training on {args.data})")
        start_eval = run_eval(0)

    reached, it = False, 0
    t0 = time.time()
    for it in range(1, args.max_iters + 1):
        lr = lr_at(it - 1, args)
        for opt in optimizers:
            for g in opt.param_groups:
                g["lr"] = lr
        for _ in range(args.grad_accum):
            x, y = train_corpus.batch("train", args.batch_size, config.block_size, device)
            if replay is not None:
                xr, yr = replay.batch("train", n_replay, config.block_size, device)
                x, y = torch.cat([xr, x[n_replay:]]), torch.cat([yr, y[n_replay:]])
            with ctx:
                _, loss = train_model(x, y)
            (loss / args.grad_accum).backward()
        if schedule and not continuous:
            schedule.mask(it)  # before importance tracking and gradient clipping
        control.after_backward()  # records this task's gradient per neuron, masks frozen neurons
        if usage is not None:
            usage.update()
        if head_freeze is not None:
            head_freeze.after_backward()
        if anchor is not None:
            anchor.add_grad()
        if continuous:
            schedule.prepare_step(optimizers[0], it, lr, args.grad_clip)
        elif args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        control.before_step()
        if projection is not None:
            projection.before_step()
        for opt in optimizers:
            opt.step()
        if projection is not None:
            projection.after_step()
        control.after_step()
        if head_freeze is not None:
            head_freeze.after_step()
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)

        if probe:
            continue
        if it % 50 == 0:
            dt = (time.time() - t0) / 50
            t0 = time.time()
            print(f"iter {it}: train loss {loss.item():.4f}{' (incl. usage cost)' if usage is not None else ''} lr {lr:.2e} {dt * 1000:.0f}ms/iter"
                  + (f" anchor penalty {anchor.penalty():.4f}" if anchor is not None else ""))
        if args.stop_at_loss is not None and it % args.stop_check_interval == 0:
            vl = val_loss(model, train_corpus, args, device, ctx)
            if vl <= args.stop_at_loss:
                print(f"iter {it}: val loss on {args.data} {vl:.4f} <= target {args.stop_at_loss:.4f}, stopping")
                reached = True
                break
        if it % args.eval_interval == 0 and it != args.max_iters:
            print(f"iter {it} eval")
            run_eval(it)

    if probe:
        report = projection.report()
        with open(os.path.join(args.out_dir, "probe.json"), "w") as f:
            json.dump({"steps": it, "args": vars(args), "results": report}, f, indent=2, allow_nan=False)
        return

    print(f"iter {it} final eval")
    if args.final_eval_iters:
        args.eval_iters = args.final_eval_iters
    final = run_eval(it, {"final": True, "reached_target": reached})
    with open(os.path.join(args.out_dir, "final.json"), "w") as f:
        json.dump({"iters": it, "train_data": args.data, "stop_at_loss": args.stop_at_loss,
                   "reached_target": reached, "start": start_eval, "final": final,
                   "args": vars(args)}, f, indent=2)
    if args.metrics_only:
        log_f.close()
        return

    # neuron stats on the training corpus + the gradient importance of this phase, so a later
    # phase knows which neurons this one used
    val_loss(model, train_corpus, args, device, ctx, track=True)
    history = history + [{
        "data": args.data, "iters": it,
        "neuron_stats": model.neuron_stats(),
        "grad_importance": [u.cpu() for u in control.importance],
    }]
    torch.save({"model": model.state_dict(), "config": vars(config), "history": history, "args": vars(args),
                "domain_tags": tags, "tokenizer": train_corpus.meta["tokenizer"]},
               os.path.join(args.out_dir, "ckpt.pt"))
    print(f"saved {os.path.join(args.out_dir, 'ckpt.pt')}")
    log_f.close()


if __name__ == "__main__":
    main()
