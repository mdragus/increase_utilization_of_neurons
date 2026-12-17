"""
Anchor protection over "units" of the whole network, not just MLP neurons.

Units:
  mlp.h<l>   one per MLP neuron:     row of c_fc (+ bias) and column of c_proj
  attn.h<l>  one per attention head: the head's rows in Q, K and V, and its columns of the
             attention output projection
  emb.tok    one per token:          its row of the token embedding (= its row of the output
             layer, the two are tied)
  emb.pos    one per position:       its row of the position embedding

Each unit has an importance (squared gradient it received on the earlier task, from the
training history for MLP neurons or from compute_memory.py for all units), normalized to mean
1 within its group. The anchor adds  lambda * sum_units importance * ||unit - unit at phase start||^2
to the loss, so units the earlier task relied on are expensive to move and unused ones are free.
"""

import torch


class UnitGroup:
    """A set of units sharing parameters; members = [(param, reduce, expand)].
    reduce: tensor shaped like param -> one value per unit (sum over the unit's entries)
    expand: one value per unit -> tensor broadcastable to param's shape"""

    def __init__(self, key, n_units, members):
        self.key, self.n_units, self.members = key, n_units, members

    def per_unit(self, fn):
        """sum over members of reduce(fn(param))"""
        total = 0
        for p, reduce, _ in self.members:
            t = fn(p)
            if t is not None:
                total = total + reduce(t)
        return total


def _rows(n):
    return (lambda t: t.float().sum(1)), (lambda v: v[:, None])


def build_units(model, which="mlp,attn,emb"):
    which = set(which.split(","))
    C, H = model.config.n_embd, model.config.n_head
    hd = C // H
    groups = []
    for l, block in enumerate(model.transformer.h):
        if "mlp" in which:
            m = block.mlp
            members = [(m.c_fc.weight, lambda t: t.float().sum(1), lambda v: v[:, None]),
                       (m.c_proj.weight, lambda t: t.float().sum(0), lambda v: v[None, :])]
            if m.c_fc.bias is not None:
                members.append((m.c_fc.bias, lambda t: t.float(), lambda v: v))
            groups.append(UnitGroup(f"mlp.h{l}", m.n_neurons, members))
        if "attn" in which:
            a = block.attn
            # c_attn.weight: (3C, C) = [q; k; v], each C rows = H heads x hd rows
            members = [(a.c_attn.weight,
                        lambda t: t.float().view(3, H, hd, C).sum((0, 2, 3)),
                        lambda v: v.view(1, H, 1, 1).expand(3, H, hd, 1).reshape(3 * C, 1)),
                       # c_proj.weight: (C, C), input columns grouped by head
                       (a.c_proj.weight,
                        lambda t: t.float().view(C, H, hd).sum((0, 2)),
                        lambda v: v.view(1, H, 1).expand(1, H, hd).reshape(1, C))]
            if a.c_attn.bias is not None:
                members.append((a.c_attn.bias,
                                lambda t: t.float().view(3, H, hd).sum((0, 2)),
                                lambda v: v.view(1, H, 1).expand(3, H, hd).reshape(3 * C)))
            groups.append(UnitGroup(f"attn.h{l}", H, members))
    if "emb" in which:
        groups.append(UnitGroup("emb.tok", model.config.vocab_size, [(model.transformer.wte.weight, *_rows(0))]))
        groups.append(UnitGroup("emb.pos", model.config.block_size, [(model.transformer.wpe.weight, *_rows(0))]))
    return groups


class UnitAnchor:
    def __init__(self, groups, importance, lam, lam_by_kind=None):
        """importance: {group key: tensor of per-unit importance}. Groups without one are skipped.
        lam_by_kind: optional {"mlp" | "attn" | "emb": lambda} overriding `lam` for that kind of unit."""
        self.lam = lam
        self.lam_by_kind = {k: v for k, v in (lam_by_kind or {}).items() if v is not None}
        self.groups, self.u, self.start = [], {}, {}
        for g in groups:
            if g.key not in importance:
                continue
            dev = g.members[0][0].device
            u = importance[g.key].to(dev).float()
            self.u[g.key] = u / u.mean() if u.mean() > 0 else u
            self.groups.append(g)
            for p, _, _ in g.members:
                self.start.setdefault(id(p), p.detach().clone())
        missing = [g.key for g in groups if g.key not in importance]
        if missing:
            print(f"anchor: no importance for {missing}, these are not protected")
        kinds = sorted({self._kind(g) for g in self.groups})
        print("anchor: protecting " + ", ".join(f"{k} (lambda={self._lam(k)})" for k in kinds)
              + f" in {len(self.groups)} groups")

    @staticmethod
    def _kind(g):
        return g.key.split(".")[0]

    def _lam(self, kind):
        return self.lam_by_kind.get(kind, self.lam)

    @torch.no_grad()
    def add_grad(self):
        """Add the anchor's gradient to .grad (call after the task gradient was recorded)."""
        for g in self.groups:
            u = self.u[g.key]
            lam = self._lam(self._kind(g))
            for p, _, expand in g.members:
                if p.grad is not None:
                    p.grad.add_((2 * lam * expand(u)).to(p.dtype) * (p - self.start[id(p)]))

    @torch.no_grad()
    def penalty(self):
        total = 0.0
        for g in self.groups:
            d = g.per_unit(lambda p: (p - self.start[id(p)]).pow(2))
            total += self._lam(self._kind(g)) * float((d * self.u[g.key]).sum())
        return total


class HeadFreeze:
    """Freeze a fraction-range of attention heads in every layer for one phase (like
    --freeze_neurons for MLP neurons): their Q/K/V rows and output-projection columns get no
    gradient and are restored after every optimizer step (so weight decay can't shrink them)."""

    def __init__(self, model, spec):
        from neuron_control import parse_range
        H = model.config.n_head
        lo, hi = parse_range(spec, H)
        self.heads = list(range(lo, hi))
        self.groups = [g for g in build_units(model, "attn")]
        dev = self.groups[0].members[0][0].device
        v = torch.zeros(H, device=dev)
        v[lo:hi] = 1
        # per member: mask of frozen entries, and the phase-start values
        self.masks = [[(p, expand(v).expand_as(p).bool()) for p, _, expand in g.members] for g in self.groups]
        self.start = {id(p): p.detach().clone() for g in self.groups for p, _, _ in g.members}

    def zero_outputs(self):
        """Set the frozen heads' output-projection columns to 0, so they add nothing to the residual stream."""
        with torch.no_grad():
            for block, g in zip(self.masks, self.groups):
                p, m = block[1]  # attention c_proj.weight
                p[m] = 0
                self.start[id(p)][m] = 0

    @torch.no_grad()
    def after_backward(self):
        for block in self.masks:
            for p, m in block:
                if p.grad is not None:
                    p.grad[m] = 0

    @torch.no_grad()
    def after_step(self):
        for block in self.masks:
            for p, m in block:
                p[m] = self.start[id(p)][m]


class EWC:
    """Elastic Weight Consolidation (Kirkpatrick et al. 2017), the per-WEIGHT version of the
    anchor: lambda * sum_weights F * (w - w_start)^2, with F = the earlier task's mean squared
    gradient per weight (diagonal Fisher, from compute_memory.py --fisher). F is normalized to
    mean 1 over the whole network, so lambda is on the same scale as the anchor's."""

    def __init__(self, model, fisher, lam):
        self.lam = lam
        self.params, self.F, self.start = [], {}, {}
        total, count = 0.0, 0
        for name, p in model.named_parameters():
            if name in fisher:
                f = fisher[name].to(p.device).float()
                self.params.append(p)
                self.F[id(p)] = f
                self.start[id(p)] = p.detach().clone()
                total, count = total + float(f.sum()), count + f.numel()
        mean = total / max(count, 1)
        for k in self.F:
            self.F[k] = self.F[k] / mean if mean > 0 else self.F[k]
        missing = [n for n, _ in model.named_parameters() if n not in fisher]
        print(f"ewc: lambda={lam}, {len(self.params)} tensors"
              + (f", no Fisher for {missing}" if missing else ""))

    @torch.no_grad()
    def add_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.add_((2 * self.lam * self.F[id(p)] * (p - self.start[id(p)])).to(p.grad.dtype))

    @torch.no_grad()
    def penalty(self):
        return sum(self.lam * float((self.F[id(p)] * (p - self.start[id(p)]).pow(2)).sum()) for p in self.params)


class UsagePenalty:
    """Protection 2: make it expensive to route activation through neurons that already received
    a lot of gradient, so new learning prefers neurons that have not been optimized much.

    Every MLP neuron has an accumulated gradient G (squared gradient summed over all training
    steps: earlier phases from the checkpoint history, plus this phase as it goes). Its cost is
    lambda * G / mean(G of its layer), and the loss adds  mean over tokens and neurons of
    cost * activation. Unlike the anchor, this does not pull weights back to old values: it
    charges for *using* a neuron, and the price keeps rising for neurons this phase relies on."""

    def __init__(self, model, control, prior=None, lam=1.0, accumulate=True):
        self.mlps, self.control, self.lam, self.accumulate = model.mlps, control, lam, accumulate
        self.G0 = [(p.float().to(m.usage_cost.device) if p is not None else torch.zeros_like(m.usage_cost))
                   for p, m in zip(prior or [None] * len(self.mlps), self.mlps)]
        for m in self.mlps:
            m.use_cost = True
        self.update()

    @torch.no_grad()
    def update(self):
        """Recompute the costs; call after control.after_backward() (which accumulates this phase's G)."""
        for i, m in enumerate(self.mlps):
            G = self.G0[i] + (self.control.importance[i] if self.accumulate else 0)
            mean = G.mean()
            m.usage_cost.copy_(self.lam * G / mean if mean > 0 else torch.zeros_like(G))
