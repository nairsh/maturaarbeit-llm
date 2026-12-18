"""Regression test for the MoE sliding-window target count."""
import unittest

import torch

from moe_bpb import score_document


class UniformModel:
    def __call__(self, input_ids):
        logits = torch.zeros((*input_ids.shape, 8), device=input_ids.device)
        return type('Output', (), {'logits': logits})()


class MoEScoringTest(unittest.TestCase):
    def test_every_predictable_token_is_scored_once(self):
        model = UniformModel()
        for length in (1, 2, 300, 512, 513, 1000, 1024, 1537):
            with self.subTest(length=length):
                nll, count = score_document(model, [0] * length, device='cpu')
                self.assertEqual(count, length - 1)
                self.assertAlmostEqual(nll, (length - 1) * torch.log(torch.tensor(8.)).item(), places=2)


if __name__ == '__main__':
    unittest.main()
