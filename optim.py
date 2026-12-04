"""
Muon and Shampoo for the hidden weight matrices; everything else stays on AdamW.

Hidden matrices ("blocks"): per layer attn.q, attn.k, attn.v (row blocks of the fused c_attn, kept
separate as the Muon post recommends), attn.proj, mlp.fc, mlp.proj. Embeddings / output layer,
layer norms and biases use AdamW (the Muon post: input and output layers should use AdamW).

Both optimizers rescale their update to an RMS of 0.2 per block, the typical size of an AdamW
update, so they can share AdamW's learning rate schedule and weight decay (the scaling used by
Moonshot's "Muon is scalable for LLM training").

Muon    : Nesterov momentum -> Newton-Schulz orthogonalization (Keller Jordan's NS5).
Shampoo : Nesterov momentum -> L^-1/4 M R^-1/4, with L, R running averages of G G^T and G^T G.
          With `memory` (see compute_memory.py), L and R also contain the first task's gradient
          statistics, so directions the first task used heavily get small steps: Shampoo whose
          memory carries over from one task to the next.
"""

import torch


def matrix_blocks(model):
    """[(name, param, row_slice)] for every hidden 2D matrix; row_slice=None means the whole param."""
    C = model.config.n_embd
    out = []
    for l, block in enumerate(model.transformer.h):
        w = block.attn.c_attn.weight
        for i, part in enumerate("qkv"):
            out.append((f"h{l}.attn.{part}", w, slice(i * C, (i + 1) * C)))
        out.append((f"h{l}.attn.proj", block.attn.c_proj.weight, None))
        out.append((f"h{l}.mlp.fc", block.mlp.c_fc.weight, None))
        out.append((f"h{l}.mlp.proj", block.mlp.c_proj.weight, None))
    return out


def get_block(t, sl):
    return t if sl is None else t[sl]


@torch.no_grad()
def newton_schulz5(G, steps=5, eps=1e-7):
    """Keller Jordan's quintic Newton-Schulz iteration: approximately U V^T for G = U S V^T."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    X = X / (X.norm() + eps)
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


@torch.no_grad()
def inv_root(M, p=4, eps=1e-5):
    """M^(-1/p) for a symmetric PSD matrix, damped by eps * mean eigenvalue. float32 (float64 is
    very slow on consumer GPUs); falls back to float64 if the float32 solver fails."""
    M = M.float()
    d = M.shape[0]
    damp = eps * (torch.trace(M) / d).clamp_min(1e-30)
    A = M + damp * torch.eye(d, device=M.device, dtype=M.dtype)
    try:
        vals, vecs = torch.linalg.eigh(A)
    except RuntimeError:
        vals, vecs = torch.linalg.eigh(A.double())
        vals, vecs = vals.float(), vecs.float()
    vals = vals.clamp_min(damp)
    return (vecs * vals.pow(-1.0 / p)) @ vecs.T


class MatrixOptimizer(torch.optim.Optimizer):
    """Muon or Shampoo over matrix_blocks(model). Only blocks whose param requires grad are used."""

    def __init__(self, model, mode, lr, weight_decay, momentum=0.95, beta2=0.99,
                 precond_every=100, memory=None, memory_weight=0.0, rms=0.2, root=4):
        assert mode in ("muon", "shampoo")
        self.blocks = [(n, p, sl) for n, p, sl in matrix_blocks(model) if p.requires_grad]
        params = list({id(p): p for _, p, _ in self.blocks}.values())
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay))
        self.mode, self.momentum, self.beta2, self.rms = mode, momentum, beta2, rms
        self.precond_every = precond_every
        self.root = root  # L^(-1/root) M R^(-1/root); Shampoo's standard is 4, smaller = stronger
        self.memory, self.memory_weight = memory, memory_weight
        self.t = 0
        self.bstate = {}  # per block: momentum, L, R, inverse roots

    def _memory_block(self, name, side, like):
        if not self.memory or self.memory_weight == 0 or name not in self.memory:
            return None
        m = self.memory[name][side].to(like.device, like.dtype)
        return m / torch.trace(m).clamp_min(1e-30)

    @torch.no_grad()
    def step(self, closure=None):
        self.t += 1
        lr = self.param_groups[0]["lr"]
        wd = self.param_groups[0]["weight_decay"]
        updates = {}
        for name, p, sl in self.blocks:
            if p.grad is None:
                continue
            g = get_block(p.grad, sl).float()
            st = self.bstate.setdefault(name, {"buf": torch.zeros_like(g)})
            st["buf"].mul_(self.momentum).add_(g)
            m = g + self.momentum * st["buf"]  # Nesterov
            if self.mode == "muon":
                d = newton_schulz5(m)
            else:
                if "L" not in st:
                    st["L"] = torch.zeros(g.shape[0], g.shape[0], device=g.device)
                    st["R"] = torch.zeros(g.shape[1], g.shape[1], device=g.device)
                st["L"].mul_(self.beta2).add_(g @ g.T, alpha=1 - self.beta2)
                st["R"].mul_(self.beta2).add_(g.T @ g, alpha=1 - self.beta2)
                if "Li" not in st or self.t % self.precond_every == 1 or self.precond_every == 1:
                    Ls, Rs = st["L"], st["R"]
                    mL, mR = self._memory_block(name, "L", Ls), self._memory_block(name, "R", Rs)
                    if mL is not None:  # mix shapes: this task's stats + the earlier task's memory
                        Ls = Ls / torch.trace(Ls).clamp_min(1e-30) + self.memory_weight * mL
                        Rs = Rs / torch.trace(Rs).clamp_min(1e-30) + self.memory_weight * mR
                    st["Li"], st["Ri"] = inv_root(Ls, self.root), inv_root(Rs, self.root)
                d = st["Li"] @ m @ st["Ri"]
            d = d * (self.rms * d.numel() ** 0.5 / (d.norm() + 1e-12))  # update RMS = self.rms
            updates.setdefault(id(p), (p, []))[1].append((sl, d))
        for p, parts in updates.values():
            if wd:
                p.mul_(1 - lr * wd)
            for sl, d in parts:
                get_block(p, sl).add_(d.to(p.dtype), alpha=-lr)


def build_optimizers(model, name, lr, weight_decay, memory=None, memory_weight=0.0, precond_every=100,
                     shampoo_root=4):
    """[AdamW for everything not handled by Muon/Shampoo, + the matrix optimizer if any]."""
    if name == "adamw":
        return [model.configure_optimizer(weight_decay, lr, (0.9, 0.95))]
    mat = MatrixOptimizer(model, name, lr, weight_decay, memory=memory, memory_weight=memory_weight,
                          precond_every=precond_every, root=shampoo_root)
    handled = {id(p) for _, p, _ in mat.blocks}
    rest = [p for p in model.parameters() if p.requires_grad and id(p) not in handled]
    decay = [p for p in rest if p.dim() >= 2]
    no_decay = [p for p in rest if p.dim() < 2]
    adam = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.95))
    return [adam, mat]
