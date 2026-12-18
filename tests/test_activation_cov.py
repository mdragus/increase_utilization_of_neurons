import contextlib
import io
import math
import unittest

import torch

from activation_cov import CovProbe, CovProtection, collect, spectra
from model import GPT, GPTConfig


class ActivationCovTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = GPT(GPTConfig(n_layer=1, n_head=2, n_embd=4, block_size=4, vocab_size=8, mlp_hidden=7))
        self.x = torch.tensor([[1, 2, 1, 3], [4, 4, 1, 2]])
        output = contextlib.ExitStack()
        self.addCleanup(output.close)
        output.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.memory = collect(self.model, [self.x[:1], self.x[1:]])
        self.block = self.model.transformer.h[0]

    def test_input_moments(self):
        self.assertTrue(self.model.training)
        torch.testing.assert_close(self.memory["transformer.wte"][0], torch.bincount(self.x.flatten(), minlength=8)/8)
        torch.testing.assert_close(self.memory["transformer.wpe"][0], torch.full((4,), .25))
        acts = {}
        hooks = []
        for name, m in self.model.named_modules():
            if isinstance(m, torch.nn.Linear):
                self.assertFalse(m._forward_pre_hooks)
                hooks.append(m.register_forward_pre_hook(lambda m, xs, n=name: acts.update({n: xs[0].detach()})))
        self.model(self.x)
        for hook in hooks:
            hook.remove()
        for name, x in acts.items():
            s, q = self.memory[name]
            x = x.flatten(0, 1)
            torch.testing.assert_close((q*s) @ q.T, x.T @ x/len(x), atol=1e-6, rtol=1e-5)

    @torch.no_grad()
    def test_tied_embedding_and_linear_direct_solution(self):
        guard = CovProtection(self.model, self.memory, "mlp,attn,emb", "cov_step", 2, raw=True)
        guard.before_step()
        params = [self.model.lm_head.weight, self.model.transformer.wpe.weight, self.block.attn.c_attn.weight]
        before = [p.clone() for p in params]
        deltas = [torch.randn_like(p) for p in params]
        for p, d in zip(params, deltas):
            p.add_(d)
        guard.after_step()
        for i, name in [(0, "lm_head"), (2, "transformer.h.0.attn.c_attn")]:
            s, q = self.memory[name]
            c = (q*s) @ q.T
            freq = self.memory["transformer.wte"][0] if i == 0 else torch.zeros(len(params[i]))
            expected = torch.stack([torch.linalg.solve((1+2*f)*torch.eye(4)+2*c, row)
                                    for row, f in zip(deltas[i], freq)])
            torch.testing.assert_close(params[i]-before[i], expected)
        torch.testing.assert_close(params[1]-before[1], deltas[1]/1.5)

    @torch.no_grad()
    def test_two_steps(self):
        self.memory["transformer.h.0.attn.c_attn"] = (torch.tensor([0., 1., 2., 5.]), torch.eye(4))
        p = self.block.attn.c_attn.weight
        for kind, expected in [("cov_step", 1.), ("cov_cumulative", .75), ("cov_hard", 0.)]:
            guard = CovProtection(self.model, self.memory, "attn", kind, 0 if kind == "cov_hard" else 2,
                                  threshold=.1)
            start = p.clone()
            for _ in range(2):
                guard.before_step()
                p.add_(1.)
                guard.after_step()
            torch.testing.assert_close((p-start)[:, 0], torch.full((12,), 2.))
            torch.testing.assert_close((p-start)[:, 1], torch.full((12,), expected))

    @torch.no_grad()
    def test_hard_projection_preserves_observed_inputs(self):
        # With very few observations there are genuine null directions.
        x = self.x[:1, :2]
        mem = collect(self.model, [x])
        guard = CovProtection(self.model, mem, "mlp,attn,emb", "cov_hard", 0., threshold=1e-5)
        logits = self.model(x)[0]
        guard.before_step()
        first = self.block.mlp.c_fc.weight.clone()
        for p in self.model.parameters():
            if p.ndim == 2:
                p.add_(torch.randn_like(p)*.1)
        guard.after_step()
        self.assertGreater((first-self.block.mlp.c_fc.weight).norm().item(), .01)
        torch.testing.assert_close(self.model(x)[0], logits, atol=1e-5, rtol=1e-5)

    @torch.no_grad()
    def test_probe_matches_filtered_adamw_including_decay(self):
        units = "mlp,attn,emb"
        probe = CovProbe(self.model, self.memory, units, [0., 3.], .01)
        guard = CovProtection(self.model, self.memory, units, "cov_step", 3.)
        opt = torch.optim.AdamW(self.model.parameters(), lr=.02, weight_decay=.2)
        params = [p for _, p, *_ in spectra(self.model, self.memory, units)]
        self.assertEqual(len(params), 6)
        for p in params:
            p.grad = torch.randn_like(p)
        start = [p.clone() for p in params]
        guard.before_step()
        probe.before_step()
        opt.step()
        proposed = [p.clone() for p in params]
        probe.after_step()
        for p, d in zip(params, proposed):
            self.assertTrue(torch.equal(p, d))
        guard.after_step()
        def norm(ps):
            return math.sqrt(sum(float((p-w).square().sum()) for p, w in zip(ps, start)))
        report = probe.report()
        self.assertEqual(report["lam0"]["retained_norm"], 1.)
        self.assertAlmostEqual(report["lam3"]["retained_norm"], norm(params)/norm(proposed), places=5)


if __name__ == "__main__":
    unittest.main()
