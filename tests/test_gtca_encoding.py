"""The encoding controls change only the selected stage of the Full model."""

import unittest

import torch
from torch import nn

from src.ultra_speed_decoding.gtca_encoding import build_model
from src.ultra_speed_decoding.raw_sat import build_raw_sat


class EncodingControlTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.inputs = ([1., -3.], [2., 0.5], 1.75)
        self.x = torch.linspace(-1., 1., 2400).reshape(3, 2, 400)
        torch.random.default_generator.manual_seed(9)
        self.full = build_raw_sat(*self.inputs, 'c08_terminal_attention').eval()
        self.rng = torch.get_rng_state()

    def control(self, name, removed, parameters):
        torch.random.default_generator.manual_seed(9)
        model = build_model(*self.inputs, name).eval()
        self.assertTrue(torch.equal(self.rng, torch.get_rng_state()))
        self.assertEqual(sum(p.numel() for p in model.parameters()), parameters)
        shared = {k: v for k, v in self.full.state_dict().items() if not k.startswith(removed)}
        torch.testing.assert_close(shared, model.state_dict(), atol=0, rtol=0)
        return model

    def projected_sequence(self):
        net = self.full
        local = net.token_pool(net.frontend(net.waveform_features(self.x)))
        return net.embedding(local.transpose(1, 2)) + net.position

    def test_bypass_keeps_position_and_terminal_attention(self):
        model = self.control('gtca_no_blocks', 'blocks.', 11269)
        self.assertIsInstance(model.blocks, nn.Identity)
        seq = self.projected_sequence()
        self.assertEqual(seq.shape, (3, 20, 64))
        pred = model(self.x)
        expected = self.full.head(self.full.readout(seq)) * self.full.target_scale
        torch.testing.assert_close(pred, expected, atol=0, rtol=0)
        pred.square().mean().backward()
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)

    def test_mean_keeps_both_blocks_and_uses_all_time_steps(self):
        model = self.control('gtca_a4b_mean', 'readout.', 60241)
        self.assertEqual(len(model.blocks), 2)
        encoded = self.full.blocks(self.projected_sequence())
        expected = self.full.head(encoded.mean(dim=1)) * self.full.target_scale
        torch.testing.assert_close(model(self.x), expected, atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
