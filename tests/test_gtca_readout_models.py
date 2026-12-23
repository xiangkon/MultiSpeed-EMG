"""Verify the two parameter-free GTCA-Net readouts and shared initialization."""

import unittest

import torch

from src.ultra_speed_decoding.gtca_ablation_models import build_gtca_ablation
from src.ultra_speed_decoding.raw_sat import build_raw_sat


class GTCAReadoutTests(unittest.TestCase):
    def build(self, name, constructor=build_gtca_ablation):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            model = constructor([0., 0.], [1., 1.], 1., name)
            return model, torch.get_rng_state()

    def test_temporal_reductions_and_gradients(self):
        for name in ('gtca_a4b_mean', 'gtca_a4c_last'):
            with self.subTest(name=name):
                model, _ = self.build(name)
                x = torch.arange(2*20*64, dtype=torch.float32).view(2, 20, 64).requires_grad_()
                out = model.readout(x)
                grad = torch.zeros_like(x)
                if name == 'gtca_a4b_mean':
                    expected = x.sum(dim=1)/20
                    grad.fill_(1/20)
                else:
                    expected = x[:, 19]
                    grad[:, 19] = 1.
                torch.testing.assert_close(out, expected)
                out.sum().backward()
                torch.testing.assert_close(x.grad, grad)

    def test_only_attention_parameters_are_removed(self):
        full, rng = self.build('c08_terminal_attention', build_raw_sat)
        shared = {k:v for k,v in full.state_dict().items() if not k.startswith('readout.')}
        for name in ('gtca_a4b_mean', 'gtca_a4c_last'):
            with self.subTest(name=name):
                model, after = self.build(name)
                self.assertTrue(torch.equal(after, rng))
                self.assertEqual(sum(p.numel() for p in model.parameters()), 60241)
                self.assertFalse(model.readout.state_dict())
                torch.testing.assert_close(model.state_dict(), shared, atol=0, rtol=0)
                y = model.eval()(torch.linspace(-1., 1., 1600).view(2, 2, 400))
                self.assertEqual(y.shape, (2, 1))
                y.sum().backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in model.parameters()))

    def test_reference_models_are_unchanged(self):
        for name in ('c08_terminal_attention', 'c07_gated_convolution'):
            with self.subTest(name=name):
                original, rng = self.build(name, build_raw_sat)
                model, after = self.build(name)
                self.assertTrue(torch.equal(after, rng))
                torch.testing.assert_close(model.state_dict(), original.state_dict(), atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
