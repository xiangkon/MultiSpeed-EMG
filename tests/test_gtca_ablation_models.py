"""Check one-factor changes and compatibility with the archived GTCA-Net models."""

import unittest

import torch

from src.ultra_speed_decoding.gtca_ablation_models import build_gtca_ablation
from src.ultra_speed_decoding.raw_sat import build_raw_sat


class GTCAAblationTests(unittest.TestCase):
    def build(self, name, constructor=build_gtca_ablation):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            model = constructor([0., 0.], [1., 1.], 1., name)
            return model, torch.get_rng_state()

    def test_only_changed_layers_are_reinitialized(self):
        full, rng = self.build('c08_terminal_attention', build_raw_sat)
        for name, changed, count in [('gtca_a2_pointwise', 'mixing', 61829),
                                     ('gtca_a3_mlp192', 'channel', 62213)]:
            with self.subTest(name=name):
                model, after = self.build(name)
                self.assertTrue(torch.equal(rng, after))
                self.assertEqual(sum(p.numel() for p in model.parameters()), count)
                state = model.state_dict()
                self.assertEqual(state.keys(), full.state_dict().keys())
                for key, value in full.state_dict().items():
                    if f'.{changed}.' not in key:
                        self.assertTrue(torch.equal(value, state[key]), key)
                for block in model.blocks:
                    if changed == 'mixing':
                        self.assertEqual(block.mixing.kernel_size, (1,))
                        self.assertEqual(block.mixing.padding, (0,))
                        self.assertEqual(block.mixing.groups, 64)
                        self.assertTrue(block.channel.gated)
                    else:
                        self.assertFalse(block.channel.gated)
                        self.assertEqual(block.channel.input.weight.shape, (192, 64))
                        self.assertEqual(block.channel.output.weight.shape, (64, 192))
                y = model.eval()(torch.linspace(-1., 1., 1600).view(2, 2, 400))
                self.assertEqual(y.shape, (2, 1))
                y.sum().backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in model.parameters()))

    def test_a4_and_full_use_archived_initializations(self):
        for name, readout, count in [('c07_gated_convolution', 'fixed', 60261),
                                     ('c08_terminal_attention', 'terminal', 62341)]:
            with self.subTest(name=name):
                model, rng = self.build(name)
                archived, original_rng = self.build(name, build_raw_sat)
                self.assertEqual(model.readout.kind, readout)
                self.assertEqual(sum(p.numel() for p in model.parameters()), count)
                self.assertTrue(torch.equal(rng, original_rng))
                torch.testing.assert_close(model.state_dict(), archived.state_dict(), atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
