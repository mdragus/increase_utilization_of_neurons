"""
Per-neuron control of MLP training: freezing, gradient-importance tracking, and protection.

A "neuron" j of an MLP layer = row j of c_fc (input weights, + bias j) and column j of c_proj
(output weights). All operations here act on those slices.

Importance u_j = sum over training steps of the squared task gradient that flowed into neuron j,
i.e. "how much gradient has already been pushed through this neuron". It is accumulated during
every phase and stored in the checkpoint, so a later phase knows which neurons earlier phases used.

Protection mode handled here (using the importance from earlier phases):

  scale  : multiplies each neuron's parameter update by 1 / (1 + lambda * u~_j).
           (Scaling the *gradient* would not work: Adam normalizes it away.)

The anchor mode (a loss penalty) lives in protection.py, which covers attention heads and
embeddings as well as MLP neurons.

u~ is u normalized to mean 1 within each layer.
"""

import torch


def parse_range(spec, n):
    """'0.5:1.0' -> neuron indices [n/2, n)."""
    lo, hi = (float(v) for v in spec.split(":"))
    return int(round(lo * n)), int(round(hi * n))


class NeuronControl:
    def __init__(self, model, freeze=None, prior_importance=None, protect="none", lam=0.0,
                 used_importance=0.01):
        self.mlps = model.mlps
        dev = self.mlps[0].c_fc.weight.device
        n = self.mlps[0].n_neurons

        self.frozen = torch.zeros(n, dtype=torch.bool, device=dev)
        if freeze:
            lo, hi = parse_range(freeze, n)
            self.frozen[lo:hi] = True

        # normalized importance from earlier phases, one tensor per layer
        self.prior = None
        if prior_importance is not None:
            self.prior = []
            for u in prior_importance:
                u = u.to(dev).float()
                self.prior.append(u / u.mean() if u.mean() > 0 else u)
        assert protect in ("none", "scale"), "anchor protection is handled by protection.UnitAnchor"
        if protect != "none" and self.prior is None:
            raise ValueError("--protect needs a checkpoint with importance from an earlier phase")
        self.protect = protect
        self.lam = lam
        self.used_importance = used_importance

        # phase-start weights: used to restore frozen neurons
        self.start = [self._params(m, clone=True) for m in self.mlps]
        # importance accumulated in this phase (total, and since the last report)
        self.importance = [torch.zeros(n, device=dev) for _ in self.mlps]
        self.window = [torch.zeros(n, device=dev) for _ in self.mlps]

    @staticmethod
    def _params(m, clone=False):
        ps = {"fc_w": m.c_fc.weight, "proj_w": m.c_proj.weight}
        if m.c_fc.bias is not None:
            ps["fc_b"] = m.c_fc.bias
        return {k: (p.detach().clone() if clone else p) for k, p in ps.items()}

    @staticmethod
    def _per_neuron(name, t):
        """Sum a per-parameter tensor (same shape as the weight) into one value per neuron."""
        if name == "fc_w":
            return t.sum(1)
        if name == "proj_w":
            return t.sum(0)
        return t  # fc_b

    @staticmethod
    def _expand(name, v):
        """Broadcast a per-neuron vector to the weight's shape."""
        if name == "fc_w":
            return v[:, None]
        if name == "proj_w":
            return v[None, :]
        return v

    def zero_frozen_outputs(self):
        """Set the frozen neurons' output weights to 0 so they add nothing to the residual stream."""
        with torch.no_grad():
            for m, s in zip(self.mlps, self.start):
                m.c_proj.weight[:, self.frozen] = 0
                s["proj_w"][:, self.frozen] = 0

    @torch.no_grad()
    def after_backward(self):
        """Call after loss.backward(), before clipping and optimizer.step()."""
        for i, m in enumerate(self.mlps):
            u = 0
            for name, p in self._params(m).items():
                if p.grad is None:
                    continue
                p.grad.mul_(self._expand(name, (~self.frozen).float()))  # no gradient into frozen neurons
                u = u + self._per_neuron(name, p.grad.float().pow(2))
            self.importance[i] += u
            self.window[i] += u

    def before_step(self):
        if self.protect == "scale":
            self._pre = [self._params(m, clone=True) for m in self.mlps]

    @torch.no_grad()
    def after_step(self):
        """Call after optimizer.step(): scale updates, and undo any change to frozen neurons
        (AdamW's weight decay would otherwise still shrink them)."""
        for i, m in enumerate(self.mlps):
            for name, p in self._params(m).items():
                if self.protect == "scale":
                    old = self._pre[i][name]
                    s = 1.0 / (1.0 + self.lam * self.prior[i])
                    p.copy_(old + (p - old) * self._expand(name, s))
                if self.frozen.any():
                    keep = self._expand(name, self.frozen.float())
                    p.copy_(keep * self.start[i][name] + (1 - keep) * p)

    def old_mask(self, layer):
        """Neurons earlier phases used (CPU bool tensor), or None without an earlier phase."""
        if self.prior is None:
            return None
        return (self.prior[layer] > self.used_importance).cpu()

    def old_grad_share(self, reset=True):
        """Per layer: fraction of this window's gradient that went into neurons earlier phases used
        (prior importance above `used_importance`). None if there is no earlier phase."""
        if self.prior is None:
            return None
        shares = []
        for u_prior, w in zip(self.prior, self.window):
            tot = float(w.sum())
            shares.append(float(w[u_prior > self.used_importance].sum()) / tot if tot > 0 else 0.0)
            if reset:
                w.zero_()
        return shares
