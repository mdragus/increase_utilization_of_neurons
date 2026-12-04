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
    def __init__(self, groups, importance, lam):
        """importance: {group key: tensor of per-unit importance}. Groups without one are skipped."""
        self.lam = lam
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
        print(f"anchor: protecting {[g.key for g in self.groups]} with lambda={lam}")

    @torch.no_grad()
    def add_grad(self):
        """Add the anchor's gradient to .grad (call after the task gradient was recorded)."""
        for g in self.groups:
            u = self.u[g.key]
            for p, _, expand in g.members:
                if p.grad is not None:
                    p.grad.add_((2 * self.lam * expand(u)).to(p.dtype) * (p - self.start[id(p)]))

    @torch.no_grad()
    def penalty(self):
        total = 0.0
        for g in self.groups:
            d = g.per_unit(lambda p: (p - self.start[id(p)]).pow(2))
            total += float((d * self.u[g.key]).sum())
        return self.lam * total
