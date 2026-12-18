import unittest

import torch

from model import GPT, GPTConfig
from train import BlockSchedule


class BlockScheduleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.model = GPT(GPTConfig(n_layer=4, n_head=2, n_embd=8, block_size=4, vocab_size=16))
        self.blocks = self.model.transformer.h

    def masks(self, mode, steps):
        schedule = BlockSchedule(self.model, mode, seed=23)
        active = []
        for step in range(1, steps + 1):
            for p in self.blocks.parameters():
                p.grad = torch.ones_like(p)
            schedule.mask(step)
            active.append([i + 1 for i, b in enumerate(self.blocks) if next(b.parameters()).grad is not None])
        return active

    def test_order_and_wrap(self):
        self.assertEqual(self.masks("alternate", 3), [[2, 4], [1, 3], [2, 4]])
        self.assertEqual(self.masks("reverse", 5), [[4], [3], [2], [1], [4]])
        self.assertEqual(self.masks("all_blocks", 2), [[1, 2, 3, 4]] * 2)

    def test_random_half_independent_of_data_rng(self):
        state = torch.get_rng_state()
        masks = self.masks("random_half", 20)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(masks, self.masks("random_half", 20))
        self.assertTrue(all(len(m) == 2 for m in masks))
        self.assertGreater(len(set(map(tuple, masks))), 2)

    def test_frozen_params_and_optimizer_state(self):
        schedule = BlockSchedule(self.model, "alternate", seed=23)
        opt = self.model.configure_optimizer(0.1, 0.01, (0.9, 0.95))
        x = torch.tensor([[1, 2, 3, 4]])
        for step in range(1, 4):
            opt.zero_grad(set_to_none=True)
            for _ in range(2):
                (self.model(x, x)[1] / 2).backward()
            # Later skipped blocks must still backpropagate into the first block.
            self.assertGreater(self.blocks[0].mlp.c_proj.weight.grad.norm().item(), 0)
            schedule.mask(step)
            before = {p: p.detach().clone() for p in self.model.parameters()}
            opt.step()
            for name, p in self.model.named_parameters():
                if not name.startswith("transformer.h."):
                    self.assertFalse(p.requires_grad)
                if p.grad is None:
                    self.assertTrue(torch.equal(before[p], p), name)
            for i, block in enumerate(self.blocks):
                weight = block.mlp.c_proj.weight
                self.assertEqual(opt.state.get(weight, {}).get("step", 0), schedule.counts[i])
                self.assertEqual(torch.equal(before[weight], weight), i % 2 != step % 2)
        self.assertEqual(schedule.counts, [1, 2, 1, 2])


if __name__ == "__main__":
    unittest.main()
