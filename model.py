"""
Small GPT based on nanoGPT (https://github.com/karpathy/nanoGPT), with two changes:

1. The MLP uses ReLU instead of GELU, so a neuron is either exactly off (0) or on (>0).
   That makes "dead" / "unused" neurons well defined.
2. Every MLP can record per-neuron activation statistics (how often each neuron fires,
   and its mean activation), which we use to measure neuron utilization.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    block_size: int = 256
    vocab_size: int = 50304  # GPT-2's 50257 padded up to a multiple of 64
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.0
    bias: bool = False
    mlp_hidden: int | None = None  # number of MLP neurons per layer; None = 4 * n_embd


class LayerNorm(nn.Module):
    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0, is_causal=True
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    """ReLU MLP. Neuron j = row j of c_fc (input weights) + column j of c_proj (output weights)."""

    def __init__(self, config):
        super().__init__()
        self.n_neurons = config.mlp_hidden or 4 * config.n_embd
        self.c_fc = nn.Linear(config.n_embd, self.n_neurons, bias=config.bias)
        self.relu = nn.ReLU()
        self.c_proj = nn.Linear(self.n_neurons, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)
        # activation statistics, only collected while self.track is True
        self.track = False
        self.register_buffer("fire_count", torch.zeros(self.n_neurons), persistent=False)
        self.register_buffer("act_sum", torch.zeros(self.n_neurons), persistent=False)
        self.n_tokens = 0
        # usage cost per neuron (protection 2, set by protection.UsagePenalty); off unless use_cost
        self.use_cost = False
        self.register_buffer("usage_cost", torch.zeros(self.n_neurons), persistent=False)

    def reset_stats(self):
        self.fire_count.zero_()
        self.act_sum.zero_()
        self.n_tokens = 0

    def forward(self, x):
        h = self.relu(self.c_fc(x))  # (B, T, n_neurons)
        if self.track:
            with torch.no_grad():
                flat = h.detach().reshape(-1, self.n_neurons)
                self.fire_count += (flat > 0).sum(0).float()
                self.act_sum += flat.sum(0).float()
                self.n_tokens += flat.shape[0]
        pen = (h * self.usage_cost.to(h.dtype)).float().mean() if (self.use_cost and self.training) else None
        return self.dropout(self.c_proj(h)), pen


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        out, pen = self.mlp(self.ln_2(x))
        return x + out, pen


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=LayerNorm(config.n_embd, bias=config.bias),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight  # weight tying

        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_num_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.transformer.wpe.weight.numel()
        return n

    @property
    def mlps(self):
        return [block.mlp for block in self.transformer.h]

    def set_tracking(self, on: bool, reset: bool = True):
        for m in self.mlps:
            m.track = on
            if reset:
                m.reset_stats()

    def neuron_stats(self):
        """Per-layer firing frequency and mean activation of every MLP neuron (CPU tensors)."""
        out = []
        for m in self.mlps:
            n = max(m.n_tokens, 1)
            out.append(
                dict(
                    fire_freq=(m.fire_count / n).cpu(),
                    mean_act=(m.act_sum / n).cpu(),
                    out_norm=m.c_proj.weight.detach().norm(dim=0).cpu(),  # ||v_j||
                )
            )
        return out

    def forward(self, idx, targets=None):
        b, t = idx.size()
        assert t <= self.config.block_size
        pos = torch.arange(0, t, dtype=torch.long, device=idx.device)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))
        usage = 0.0
        for block in self.transformer.h:
            x, pen = block(x)
            if pen is not None:
                usage = usage + pen
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            loss = loss + usage  # usage cost of MLP neurons (protection 2), 0 unless enabled
        return logits, loss

    def configure_optimizer(self, weight_decay, learning_rate, betas):
        params = [p for p in self.parameters() if p.requires_grad]
        decay = [p for p in params if p.dim() >= 2]
        no_decay = [p for p in params if p.dim() < 2]
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
        return idx
