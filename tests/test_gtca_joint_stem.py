"""Check GTCA-Net A1 initialization, geometry and waveform normalization."""

import unittest

import torch
from torch import nn

from src.ultra_speed_decoding.gtca_ablation_models import build_gtca_ablation
from src.ultra_speed_decoding.gtca_combined import build_combined
from src.ultra_speed_decoding.raw_sat import build_raw_sat


class GTCAJointStemTests(unittest.TestCase):
    def build(self, name='gtca_a1_joint_stem', builder=build_gtca_ablation):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            model = builder([1., -3.], [2., 0.5], 1.75, name)
            return model.eval(), torch.get_rng_state()

    def test_shared_layers_and_rng(self):
        full, rng = self.build('c08_terminal_attention', build_raw_sat)
        joint, after = self.build()
        self.assertTrue(torch.equal(after, rng))
        self.assertEqual(sum(p.numel() for p in joint.parameters()), 62485)
        def shared(model):
            return {k:v for k,v in model.state_dict().items() if not k.startswith('muscle_stems.')}
        torch.testing.assert_close(shared(joint), shared(full), atol=0, rtol=0)

    def test_joint_convolution_and_single_normalization(self):
        model, _ = self.build()
        conv, activation, pool = model.muscle_stems
        self.assertIsInstance(conv, nn.Conv1d)
        self.assertEqual((conv.weight.shape,conv.groups,conv.padding), ((16,2,9),1,(4,)))
        self.assertIsInstance(activation, nn.LeakyReLU)
        self.assertEqual(activation.negative_slope, 0.3)
        self.assertIsInstance(pool, nn.MaxPool1d)
        x = torch.linspace(-5., 3., 1600).view(2, 2, 400).requires_grad_()
        normalized = torch.stack([(x[:, 0] - 1.) / 2., (x[:, 1] + 3.) / 0.5], dim=1)
        features = model.waveform_features(x)
        self.assertEqual(features.shape, (2, 16, 100))
        torch.testing.assert_close(features, model.muscle_stems(normalized))
        y = model(x)
        self.assertEqual(y.shape, (2, 1))
        y.sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))
        self.assertTrue((conv.weight.grad.abs().sum((0,2)) > 0).all())

    def test_combined_matches_a1_stem_and_a2_blocks(self):
        a1, rng = self.build()
        a2, _ = self.build('gtca_a2_pointwise')
        model, after = self.build('gtca_joint_pointwise', build_combined)
        self.assertTrue(torch.equal(after, rng))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 61973)
        expected = {k: v for k, v in a2.state_dict().items() if not k.startswith('muscle_stems.')}
        expected.update({k: v for k, v in a1.state_dict().items() if k.startswith('muscle_stems.')})
        torch.testing.assert_close(model.state_dict(), expected, atol=0, rtol=0)
        self.assertEqual([(b.mixing.kernel_size, b.mixing.groups) for b in model.blocks],
                         [((1,), 64), ((1,), 64)])
        self.assertEqual(model(torch.zeros(2, 2, 400)).shape, (2, 1))

    def test_delegated_models_unchanged(self):
        for name in ('c08_terminal_attention', 'c07_gated_convolution'):
            with self.subTest(name=name):
                original, rng = self.build(name, build_raw_sat)
                model, after = self.build(name)
                self.assertTrue(torch.equal(after, rng))
                torch.testing.assert_close(model.state_dict(), original.state_dict(), atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
