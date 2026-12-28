"""Training-only construction of unsmoothed speed loss candidates."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.ultra_speed_decoding.data import ROOT, SPEEDS, read_json
from src.ultra_speed_decoding.gtca_losses import prepare_gtca_loss
from src.ultra_speed_decoding.gtca_loss_search import training_options, weights_for


class LossRuleTests(unittest.TestCase):
    def test_ordinal_and_data_derived_weights(self):
        expected = {
            'uniform': np.ones(3)/3,
            'rank_distance': np.array([2., 3., 2.])/7,
            'interval_mean': np.array([11., 14., 11.])/36,
            'rms_distance': np.array([1/4, 1/3, 1/5])/(1/4 + 1/3 + 1/5),
            'log_rms_distance': np.array([2., 3., 2.])/7,
        }
        rules = read_json(ROOT/'configs/ultra_speed_decoding/gtca_loss_search.json')['candidates']
        self.assertCountEqual(rules, expected)
        for rule in rules:
            for scale in (1., 100.):
                actual = weights_for(rule, np.array([1., 2., 4.]) * scale)
                np.testing.assert_allclose(actual, expected[rule])
            np.testing.assert_allclose(weights_for(rule, [4., 2., 1.]), expected[rule][::-1])
        with self.assertRaises(ValueError):
            weights_for('log_rms_distance', [0., 1., 2.])

    def test_training_pool_and_unsmoothed_loss(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            data = {f'train_{s}_y': np.array([v, -v]) for s,v in zip(SPEEDS,[1.,2.,4.])}
            np.savez(cache/'P05.npz', **data)
            options, rms = training_options(cache, ['P05'], ['rms_distance'],
                {'matched_to': None, 'training_speeds': list(SPEEDS)}, {'ablation':'c08_terminal_attention'})
        self.assertEqual(list(rms['P05'].values()), [1., 2., 4.])
        loss = options['rms_distance']['P05']['trial_loss']
        residual = torch.tensor([3., 4., 5., 12., 8., 15.], dtype=torch.float64, requires_grad=True)
        groups = {s: {'y': data[f'train_{s}_y']} for s in SPEEDS}
        objective, _ = prepare_gtca_loss(loss, torch.zeros_like(residual), groups, None, SPEEDS, 1.)
        value = objective(residual, torch.arange(6))
        self.assertAlmostEqual(value.item(), np.dot(loss['weights'], [5., 13., 17.])/np.sqrt(2))
        value.backward()
        self.assertTrue(torch.isfinite(residual.grad).all())


if __name__ == '__main__':
    unittest.main()
