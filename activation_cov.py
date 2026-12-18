"""Protect layer outputs on earlier inputs using uncentered second moments.

Memory stores each C as (eigenvalues, eigenvectors), or as a vector for
one-hot inputs. The tied embedding has both a row and a column penalty.
"""
import hashlib
import math

import torch
from torch import nn


def fingerprint(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def modules(model):
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Embedding)):
            yield name, module


@torch.no_grad()
def collect(model, batches):
    """One eval-mode forward pass per batch. No labels or backward pass."""
    sums, counts, hooks = {}, {}, []
    was_training = model.training

    def record(name, module, inputs):
        x = inputs[0].detach()
        if isinstance(module, nn.Embedding):
            ids = x.flatten()
            # wpe receives one sequence of positions, broadcast across the batch.
            sums[name].scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.float32))
            counts[name] += ids.numel()
        else:
            x = x.reshape(-1, module.in_features).float()
            sums[name].addmm_(x.T, x)
            counts[name] += x.shape[0]

    try:
        model.eval()
        for name, module in modules(model):
            shape = (module.num_embeddings,) if isinstance(module, nn.Embedding) else (module.in_features,) * 2
            sums[name] = torch.zeros(shape, device=module.weight.device, dtype=torch.float32)
            counts[name] = 0
            hooks.append(module.register_forward_pre_hook(lambda m, xs, n=name: record(n, m, xs)))
        for x in batches:
            model(x)
    finally:
        for hook in hooks:
            hook.remove()
        model.train(was_training)

    result = {}
    for name in list(sums):
        if not counts[name]:
            raise ValueError(f"no observations for {name}")
        c = sums.pop(name).div_(counts[name])
        if c.ndim == 1:
            result[name] = (c.cpu(), None)
            continue
        # Decompose once for all lambdas. MPS doesn't support double precision.
        if c.device.type == "mps":
            c = c.cpu()
        try:
            values, basis = torch.linalg.eigh(c)
        except RuntimeError:
            values, basis = torch.linalg.eigh(c.cpu().double())
        if not torch.isfinite(values).all():
            raise ValueError(f"non-finite activation spectrum for {name}")
        result[name] = (values.clamp_min_(0).float().cpu(), basis.float().cpu())
        print(f"  {name}: {len(values)} directions, {counts[name]:,} inputs")
    return result


def load_cov(path, checkpoint):
    if not path or checkpoint == "scratch":
        raise ValueError("covariance protection needs --init_from and --importance_from (compute_memory.py --act_cov)")
    memory = torch.load(path, map_location="cpu", weights_only=True)
    if "act_cov" not in memory or memory.get("sha256") != fingerprint(checkpoint):
        raise ValueError("missing activation covariance or wrong checkpoint. Rebuild with compute_memory.py --act_cov")
    return memory["act_cov"]


def spectra(model, memory, units, raw=False):
    """Yield the penalty eigenvalues in parameter coordinates and right basis."""
    kinds = set(units.split(","))
    if not kinds <= {"mlp", "attn", "emb"}:
        raise ValueError("expected a comma-separated subset of mlp,attn,emb")

    def read(name, size):
        values, basis = memory[name]
        if values.shape != (size,) or (basis is not None and basis.shape != (size, size)):
            raise ValueError(f"covariance shape mismatch for {name}")
        if not raw:
            values = values / values.mean().clamp_min(1e-30)
        return values, basis

    for name, m in modules(model):
        if name == "lm_head":  # already handled with wte, never update twice
            continue
        kind = "emb" if isinstance(m, nn.Embedding) else "attn" if ".attn." in name else "mlp"
        p = m.weight
        if kind not in kinds or not p.requires_grad:
            continue
        rows, cols = p.shape
        if kind == "emb":
            freq, _ = read(name, rows)
            vals, basis = freq[:, None], None
            if name == "transformer.wte":
                assert model.lm_head.weight is p
                output, basis = read("lm_head", cols)
                vals = vals + output[None, :]
        else:
            vals, basis = read(name, cols)
        yield name, p, vals.to(p.device), None if basis is None else basis.to(p.device).contiguous()


def factors(vals, lam, threshold=None):
    if threshold is not None:
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("hard threshold must be finite and nonnegative")
        return (vals <= threshold).float()
    if not math.isfinite(lam) or lam < 0:
        raise ValueError("lambda must be finite and nonnegative")
    return (1 + lam * vals).reciprocal()


class CovProtection:
    """Filter the final optimizer displacement, including decoupled weight decay."""
    @torch.no_grad()
    def __init__(self, model, memory, units, mode, lam, threshold=1e-5, raw=False):
        self.cumulative = mode == "cov_cumulative"
        self.entries = []
        hard = mode == "cov_hard"
        if hard and lam != 0:
            raise ValueError("cov_hard uses --cov_threshold instead of --protect_lambda")
        for name, p, vals, basis in spectra(model, memory, units, raw):
            if not hard and lam == 0:
                continue  # exact identity, even with roundoff
            gain = factors(vals, lam, threshold if hard else None)
            print(f"{name}: mean update multiplier {gain.mean().item():.5g}")
            # For small cumulative lambdas subtract the rejected component.
            # Reconstructing an almost-identity matrix from FP32 eigenvectors
            # would repeatedly round-trip the entire accumulated displacement.
            if self.cumulative:
                gain = -(lam * vals) * gain
            if gain.ndim == 1:
                # Q, K, V share a single input and use the same right multiplier.
                gain = (basis * gain) @ basis.T
                basis = None
            self.entries.append((p, p.detach().clone(), gain, basis))

    @torch.no_grad()
    def before_step(self):
        if not self.cumulative:
            for p, ref, _, _ in self.entries:
                ref.copy_(p)

    @torch.no_grad()
    def after_step(self):
        for p, ref, gain, basis in self.entries:
            delta = p - ref
            if not self.cumulative:
                p.copy_(ref)
            if basis is not None:  # tied token lookup + output classifier
                p.addmm_((delta @ basis).mul_(gain), basis.T)
            elif gain.size(1) == 1:  # positional lookup
                p.addcmul_(delta, gain)
            else:
                p.addmm_(delta, gain)


class CovProbe:
    """Measure retention on one unprotected trajectory shared by every candidate."""
    def __init__(self, model, memory, units, lambdas, threshold, raw=False):
        self.entries = []
        self.settings = [(f"lam{v:g}", v, None) for v in lambdas] + [(f"hard-le{threshold:g}", 0, threshold)]
        for name, p, vals, basis in spectra(model, memory, units, raw):
            self.entries.append((name, p, torch.empty_like(p), vals, basis, torch.zeros_like(vals)))

    @torch.no_grad()
    def before_step(self):
        for _, p, ref, *_ in self.entries:
            ref.copy_(p)

    @torch.no_grad()
    def after_step(self):
        for _, p, ref, vals, basis, energy in self.entries:
            delta = p - ref
            if basis is not None:
                delta = delta @ basis
            power = delta.square_()
            if vals.ndim == 1:
                power = power.sum(0)
            elif basis is None:
                power = power.sum(1, keepdim=True)
            energy.add_(power)

    @torch.no_grad()
    def report(self):
        result = {}
        for key, lam, cutoff in self.settings:
            rows = {}
            total = kept = size = mass = 0
            for name, p, _, vals, _, energy in self.entries:
                gain = factors(vals, lam, cutoff)
                e = energy.sum().item()
                f = (energy * gain.square()).sum().item()
                avg = gain.mean().item()
                rows[name] = {"mean_gain": avg, "retained_norm": math.sqrt(f/e) if e else None}
                total += e
                kept += f
                mass += avg * p.numel()
                size += p.numel()
            if not total:
                raise ValueError("probe observed no updates")
            ratio = math.sqrt(kept / total)
            result[key] = {"mean_gain": mass/size, "retained_norm": ratio, "matrices": rows}
            print(f"{key:>16}    mean gain {mass/size:.4f}    retained update norm {ratio:.4f}")
        return result
