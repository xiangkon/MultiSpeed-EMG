"""Model invariants, supervision scope, and the exact gain decomposition."""
import json
import unittest

import numpy as np
import torch

from src.bham_speed_decoding.adaptive import AdaptiveGTCA, loss
from src.bham_speed_decoding.adaptive_evaluation import diagnostics
from src.bham_speed_decoding.adaptive_training import cycle_rms, SPEC


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads(SPEC.read_text())
        torch.manual_seed(123)
        torch.set_num_threads(1)

    def test_models(self):
        for kind in self.spec['models']:
            net = AdaptiveGTCA(kind,self.spec,2.,1.2).eval()
            x = torch.randn(8,2,400)
            parts = net.components(x)
            pred,base,scale,extra = parts
            self.assertEqual(pred.shape,(8,))
            torch.testing.assert_close(net(x),pred)
            torch.testing.assert_close(scale, torch.full_like(scale,1. if kind=='gain' else .6))
            if kind=='gain':
                torch.testing.assert_close(pred,base)
                torch.testing.assert_close(extra,torch.zeros_like(extra))
            else:
                torch.testing.assert_close(pred,base*scale)
            value = loss(parts,torch.linspace(-1,1,8),torch.tensor([.5,.8]),
                         torch.ones(8)*.7,kind,self.spec)
            value.backward()
            for p in net.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(net.modulator[-1].weight.grad.abs().sum().item(),0.)

    def test_mixed_mse_matches_single_objective(self):
        spec = dict(self.spec,mixed_loss='L1')
        truth = torch.linspace(-1,1,8)
        for kind in spec['models']:
            net = AdaptiveGTCA(kind,spec,2.,1.2).eval()
            parts = net.components(torch.randn(8,2,400))
            amplitude = torch.full_like(truth,.7)
            mixed = loss(parts,truth,torch.tensor([.5,1.2]),amplitude,kind,spec)
            single = loss(parts,truth,torch.tensor([.5]),amplitude,kind,spec)
            torch.testing.assert_close(mixed,single)
            mixed.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_training_amplitudes(self):
        data = {'slow':dict(y=np.array([3.,-3.,4.,-4.]),time=np.arange(4))}
        cycles = [dict(speed='slow',split='train',start=i,end=i+2,windows=2) for i in (0,2)]
        cycles.append(dict(speed='slow',split='test',start=4,end=8,windows=4))
        np.testing.assert_array_equal(cycle_rms(data,cycles,['slow']),[3.,3.,4.,4.])
        cycles[0]['split']='val'
        with self.assertRaises(ValueError):
            cycle_rms(data,cycles,['slow'])

    def test_error_decomposition(self):
        actual = np.arange(-4.,5.)
        d = diagnostics(actual,1.25*actual+.3)
        self.assertAlmostEqual(d['gain_error'],.25)
        self.assertAlmostEqual(d['bias_mse'],.09)
        self.assertAlmostEqual(d['residual_mse'],0.)
