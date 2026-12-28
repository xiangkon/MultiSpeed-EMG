"""Reference formulas and aggregation for the six BHaM objectives."""
import unittest
import numpy as np
import torch

from src.bham_speed_decoding.losses import objective
from src.bham_speed_decoding.loss_evaluation import summarize


class LossTests(unittest.TestCase):
    def test_six_formulas_and_gradients(self):
        y = np.array([[-1.,0.,1.,2.],[-3.,-1.,2.,4.]])
        p = np.array([[0.,0.,1.,1.],[-4.,-2.,3.,5.]])
        rms = np.array([1.2,2.6])
        mse = ((p-y)**2).mean(1)
        base = (np.sqrt(mse)/rms).mean()
        gain = np.array([np.polyfit(a,b,1)[0] for a,b in zip(y,p)])
        cov = np.mean((p-p.mean(1,keepdims=True))*(y-y.mean(1,keepdims=True)),1)
        ccc = 2*cov/(y.var(1)+p.var(1)+(y.mean(1)-p.mean(1))**2)
        targets = [mse.mean(),np.sqrt(mse).mean(),(mse/rms**2).mean(),base,
                   base+.1*np.mean((gain-1)**2),base+.1*np.mean(1-ccc)]
        for i,expected in enumerate(targets,1):
            pred = torch.tensor(p,requires_grad=True)
            loss = objective(f'L{i}',pred,torch.tensor(y),torch.tensor(rms),.1,1e-6)
            self.assertAlmostEqual(loss.item(),expected)
            loss.backward()
            self.assertTrue(torch.isfinite(pred.grad).all())

    def test_percent_uses_ratio_of_group_means(self):
        cfg = dict(subjects=['a','b'],seeds=[0,1],statistics_seed=1,bootstrap=200)
        rows = [dict(subject=s,seed=k,speed=v,loss=c,rmse=value+k)
                for v in ('slow','fast') for k in cfg['seeds']
                for c,vals in [('single',[1,3]),('L1',[2,3])]
                for s,value in zip(cfg['subjects'],vals)]
        for r in summarize(rows,cfg,['L1']):
            self.assertAlmostEqual(r['increase_pct'],20.)
