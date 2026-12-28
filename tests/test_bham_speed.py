"""Protocol and paired inference checks for the BHaM two-speed study."""
from itertools import product
import json
import unittest

import numpy as np
from scipy.stats import rankdata
import torch

from src.bham_speed_decoding.analysis import signed_rank, effects, NAMES
from src.bham_speed_decoding.data import windows, SPEEDS
from src.bham_speed_decoding.study import CONFIG, model, schedule, interval_loss


class BhamSpeedTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(CONFIG.read_text())

    def test_two_speed_protocol(self):
        self.assertEqual(len(set(self.cfg['subjects'])), 22)
        for name,count in self.cfg['models'].items():
            net = model(name, self.cfg['channels'])
            self.assertEqual(sum(p.numel() for p in net.parameters()),count)
        draws = schedule([37, 121], 100, 64, 1)
        self.assertTrue(np.all((draws < 37).sum(1)==32))
        self.assertTrue(np.array_equal(draws,schedule([37,121],100,64,1)))
        err = torch.tensor([3.,4.,0.,2.])
        loss = interval_loss(err,torch.tensor([0,0,1,1]),torch.tensor([.5,.5]))
        self.assertAlmostEqual(float(loss), (np.sqrt(12.5)+np.sqrt(2))/2,places=6)

    def test_windows_and_label_clock(self):
        t = 7+np.arange(12000)/3000
        raw = np.stack([np.sin(2*np.pi*hz*t) for hz in [60,100]],axis=1)
        cycles = [dict(start=7.,end=9.),dict(start=9.,end=11.)]
        data = windows(t,raw,np.full(len(t),-60.),cycles,self.cfg)
        self.assertEqual(data['x'].shape[1:],(2,400))
        self.assertAlmostEqual(data['time'][0],7.4)
        self.assertAlmostEqual(data['time'][-1],10.8)
        self.assertFalse(np.any((data['time']>=9)&(data['time']<9.2)))
        np.testing.assert_allclose(data['y'],-np.pi/3)
        np.testing.assert_allclose(np.abs(data['x']).mean(2,dtype=np.float64),
                                   data['features'][:,2:4],rtol=1e-7)
        t[6000:] += .01
        with self.assertRaises(ValueError):
            windows(t,raw,np.ones(len(t)),cycles,self.cfg)

    def test_signed_rank_with_ties(self):
        for values in ([0,0],[-2,0,1,1,-4,5,6],[1,2,3,4,5]):
            x = np.asarray([v for v in values if v])
            ranks = rankdata(abs(x))
            null = [abs(np.dot(signs,ranks)) for signs in product([-1,1],repeat=len(x))]
            self.assertEqual(signed_rank(x),np.mean(np.array(null)>=abs(np.sign(x)@ranks)))

    def test_ratio_of_means(self):
        group = {(m,c,v):np.array([[1.],[3.]]) for m in NAMES for c in (*SPEEDS,'mixed') for v in SPEEDS}
        group['gtca','mixed','slow'] = np.array([[2.],[3.]])
        changes, tests = effects(group,dict(self.cfg,subjects=['a','b'],bootstrap=100))
        self.assertEqual(changes['gtca','slow'][2],25.)
        self.assertEqual(len(tests),34)
        self.assertTrue(all(t['p']<=t['holm']<=1 for t in tests))
