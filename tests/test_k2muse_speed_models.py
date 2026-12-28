"""CPU checks of the five-channel model contracts used by the K2MUSE trainer."""

import unittest

import torch
from torch.nn import functional as F

from src.k2muse_speed_decoding.models import build_model, descriptions


class K2MuseSpeedModelsTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(17)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_models_have_scalar_output_and_trainable_parameters(self):
        sizes = {'gtca': 70053, 'cnn_lstm': 200881, 'cnn': 91249, 'mlp': 6241}
        self.assertEqual(set(descriptions()), set(sizes))
        for name, size in sizes.items():
            with self.subTest(model=name):
                model = build_model(name)
                self.assertEqual(sum(p.numel() for p in model.parameters()), size)
                x = torch.randn(3, 15) if name == 'mlp' else torch.randn(3, 5, 400)
                x.requires_grad_()
                velocity = model(x)
                self.assertEqual(velocity.shape, (3,))
                (velocity - torch.tensor([-1., 0., 1.])).square().mean().backward()
                self.assertTrue(torch.isfinite(x.grad).all())
                muscle_grad = x.grad.view(3, 3, 5).transpose(1, 2) if name == 'mlp' else x.grad
                self.assertTrue((muscle_grad.abs().sum((0, 2)) > 0).all())
                for key, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, key)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), key)
                restored = build_model(name).eval()
                restored.load_state_dict(model.state_dict())
                with torch.no_grad():
                    single = restored(x[:1])
                    self.assertEqual(single.shape, (1,))
                    torch.testing.assert_close(single, model.eval()(x)[:1])
                    # The training loop handles the conversion from normalized output to rad/s.
                    output, = [m for m in restored.modules() if isinstance(m, torch.nn.Linear)
                               and m.out_features == 1 and m.bias is not None]
                    output.weight.zero_()
                    output.bias.fill_(-0.75)
                    torch.testing.assert_close(restored(x), torch.full((3,), -0.75))

    def test_grouped_stem_matches_five_separate_branches(self):
        x = torch.randn(4, 5, 400)
        for name in ('gtca', 'cnn_lstm', 'cnn'):
            with self.subTest(model=name):
                model = build_model(name)
                conv = model.stem[0]
                independent = []
                for i in range(5):
                    kernels = slice(8*i, 8*(i+1))
                    values = F.conv1d(x[:, i:i+1], conv.weight[kernels], conv.bias[kernels], padding=4)
                    independent.append(F.max_pool1d(F.leaky_relu(values, 0.3), 4))
                torch.testing.assert_close(model.stem(x), torch.cat(independent, dim=1))

    def test_rejects_ultra_dimensions_and_unknown_models(self):
        with self.assertRaises(ValueError):
            build_model('unregistered')
        for name in descriptions():
            with self.subTest(model=name), self.assertRaises(ValueError):
                build_model(name)(torch.randn(2, 6) if name == 'mlp' else torch.randn(2, 2, 400))
