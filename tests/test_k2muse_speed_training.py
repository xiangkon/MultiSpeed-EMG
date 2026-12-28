import unittest

import numpy as np
import torch

from src.k2muse_speed_decoding.training import (
    SPEEDS, fit, interval_loss, predict, scaler, schedule, scores,
)


class TrainingTest(unittest.TestCase):
    def test_matches_ultra_draws(self):
        for sizes in ([19], [19, 27, 45]):
            for seed in range(5):
                rng = np.random.default_rng(seed)
                offsets = np.cumsum([0, *sizes[:-1]])
                n, extra = divmod(64, len(sizes))
                plan = [np.concatenate([
                    rng.choice(np.arange(length), size=n+((i-step) % len(sizes) < extra),
                               replace=True)+offset
                    for i, (length, offset) in enumerate(zip(sizes, offsets))])
                    for step in range(1, 101)]
                np.testing.assert_array_equal(schedule(sizes, 100, 64, seed), plan)

    def test_group_rmse_and_gradients(self):
        error = torch.tensor([1., -1., 2., -2., 2., -3., 3.], requires_grad=True)
        group = torch.tensor([0, 0, 1, 1, 1, 2, 2])
        loss = interval_loss(error, group, torch.tensor([11., 14., 11.])/36)
        loss.backward()
        self.assertAlmostEqual(loss.item(), 2.)
        np.testing.assert_allclose(error.grad.numpy(),
                                   np.array([11/2, -11/2, 14/3, -14/3, 14/3, -11/2, 11/2])/36,
                                   rtol=1e-6)

    def test_scaler_and_checkpoint(self):
        rng = np.random.default_rng(2)
        data = {s: {'x': np.full((i+6, 5, 400), i*3, np.float32),
                    'features': rng.normal(size=(i+6, 15)).astype('float32'),
                    'y': rng.normal(size=i+6).astype('float32')}
                for i, s in enumerate(SPEEDS)}
        m, std = scaler(data, SPEEDS, 'x')
        np.testing.assert_allclose(m, 3.)
        np.testing.assert_allclose(std, np.sqrt(6))
        cfg = dict(target_scale_rad_s=np.pi*100/180, gtca_mixed_weights=[11, 14, 11],
                   batch_size=64, updates=15, validation_interval=5, mlp_lr=.001)
        saved = fit(data, data, 'mlp', 'mixed', 2, cfg, device='cpu')
        self.assertEqual(saved['selected_step'], min(saved['history'], key=lambda row: row[2])[0])
        predictions = predict(saved, data, 'cpu')
        mse = np.mean([np.mean((predictions[s]-data[s]['y'])**2) for s in SPEEDS])
        self.assertAlmostEqual(mse, saved['validation_mse'], places=5)

    def test_physical_metrics(self):
        target = np.array([1., -1., 3., -3.])
        result = scores(target, target+1.)
        self.assertAlmostEqual(result['rmse'], 1.)
        self.assertAlmostEqual(result['nrmse'], 1/np.sqrt(5))
        self.assertAlmostEqual(result['r2'], .8)
        self.assertAlmostEqual(result['r'], 1.)
        self.assertAlmostEqual(result['error_std'], 0.)
