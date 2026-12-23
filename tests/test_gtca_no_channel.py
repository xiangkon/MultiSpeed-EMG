"""Verify GTCA-Net with the two channel residual branches removed."""

import unittest

import torch
from torch import nn

from src.ultra_speed_decoding.gtca_no_channel import build_no_channel
from src.ultra_speed_decoding.raw_sat import build_raw_sat


class GTCANoChannelTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(17)
        self.inputs = ([1., -3.], [2., 0.5], 1.75)
        self.model = build_no_channel(*self.inputs, 'gtca_no_channel')

    def test_shared_initialization_and_parameter_count(self):
        after = torch.get_rng_state()
        torch.random.default_generator.manual_seed(17)
        full = build_raw_sat(*self.inputs, 'c08_terminal_attention')
        self.assertTrue(torch.equal(after, torch.get_rng_state()))
        expected = {k: t for k, t in full.state_dict().items()
                    if '.channel.' not in k and '.channel_norm.' not in k}
        torch.testing.assert_close(self.model.state_dict(), expected, rtol=0, atol=0)
        self.assertEqual(sum(p.numel() for p in self.model.parameters() if p.requires_grad), 12293)

    def test_only_temporal_residual_remains(self):
        model = self.model.eval()
        self.assertEqual(len(model.blocks), 2)
        self.assertEqual(model.readout.kind, 'terminal')
        sequence = torch.randn(3, 20, 64)
        for dilation, block in enumerate(model.blocks, 1):
            self.assertIsNone(block.channel)
            self.assertIsInstance(block.channel_norm, nn.Identity)
            self.assertIsInstance(block.time_norm, nn.LayerNorm)
            self.assertEqual(block.mixing.kernel_size, (5,))
            self.assertEqual(block.mixing.dilation, (dilation,))
            self.assertEqual(block.mixing.groups, 64)
            self.assertEqual(block.dropout.p, 0.2)
            mixed = block.mixing(block.time_norm(sequence).transpose(1, 2)).transpose(1, 2)
            torch.testing.assert_close(block(sequence), sequence + mixed, rtol=0, atol=0)

    def test_training_step_updates_both_temporal_convolutions(self):
        model = self.model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.000148)
        before = [b.mixing.weight.detach().clone() for b in model.blocks]
        pred = model(torch.randn(4, 2, 400))
        self.assertEqual(pred.shape, (4, 1))
        nn.MSELoss()(pred, torch.randn_like(pred)).backward()
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)
        optimizer.step()
        for prior, block in zip(before, model.blocks):
            self.assertFalse(torch.equal(prior, block.mixing.weight))


if __name__ == '__main__':
    unittest.main()
