"""Two-muscle inputs use the same waveform, features and target clocks as the primary run."""
import unittest

import numpy as np
import torch

from src.k2muse_speed_decoding.inputs import FIVE, TWO, PARAMETERS, build_model, select_inputs
from src.k2muse_speed_decoding.training import fit, predict
from src.ultra_speed_decoding.gtca_net import GTCANet
from src.ultra_speed_decoding.raw_waveform_controls import WaveformControl
from src.ultra_speed_decoding.training import SpeedMLP


class InputTests(unittest.TestCase):
    def setUp(self):
        self.block = dict(x=np.arange(2*5*400).reshape(2,5,400),
                          features=np.arange(30).reshape(2,15),
                          y=np.array([1.,-2.]), time=np.array([.4,.42]))
        self.data = {'train': {'slow': self.block}}

    def test_fixed_muscles_feature_order_and_time(self):
        self.assertIs(self.data, select_inputs(self.data, FIVE))
        selected = select_inputs(self.data, TWO)['train']['slow']
        np.testing.assert_array_equal(selected['x'], self.block['x'][:,[0,3]])
        np.testing.assert_array_equal(selected['features'], self.block['features'][:,[0,3,5,8,10,13]])
        for k in ('time','y'):
            self.assertIs(selected[k],self.block[k])
        with self.assertRaises(ValueError):
            select_inputs(self.data, ['BF','RF'])
        with self.assertRaises(ValueError):
            select_inputs({'val':{'normal':selected}}, TWO)

    def test_original_network_classes_and_output(self):
        torch.set_num_threads(1)
        for m, cls in zip(('gtca','cnn_lstm','cnn','mlp'),
                          (GTCANet,WaveformControl,WaveformControl,SpeedMLP)):
            net = build_model(m,TWO)
            self.assertIsInstance(net, cls)
            self.assertEqual(sum(p.numel() for p in net.parameters()),PARAMETERS[m])
            x = torch.randn(7,6) if m=='mlp' else torch.randn(7,2,400)
            y = net(x).reshape(-1)
            self.assertEqual(y.shape,(7,))
            y.square().mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_dual_fit_and_prediction_shapes(self):
        torch.set_num_threads(1)
        cfg = dict(channels=list(TWO),target_scale_rad_s=np.pi*100/180,
                   batch_size=6,updates=2,validation_interval=1,gtca_mixed_weights=[11,14,11],
                   waveform_lr=.000148,waveform_gradient_clip=1.,mlp_lr=.001)
        selected = select_inputs(self.data,TWO)['train']['slow']
        pool = {speed:selected for speed in ('slow','normal','fast')}
        for m in PARAMETERS:
            result = fit(pool,pool,m,'mixed',0,cfg,device='cpu')
            self.assertEqual(result['channels'],TWO)
            self.assertEqual(result['mean'].numel(), 6 if m=='mlp' else 2)
            pred = predict(result,pool,'cpu')
            self.assertEqual(pred['slow'].shape,(2,))
            self.assertAlmostEqual(float(np.mean((pred['slow']-selected['y'])**2)),
                                   result['validation_mse'],places=5)
