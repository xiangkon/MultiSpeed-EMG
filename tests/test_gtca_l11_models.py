import unittest
import numpy as np
import torch
from src.gtca_l11_study import KINDS,TRAINED,factory
from src.gtca_l11_evaluation import summarize,adjust,scale_tests
from src.gtca_shared_training import objective


class DirectL11(unittest.TestCase):
    def test_physical_loss(self):
        v = torch.tensor([.2,.5,1.2],requires_grad=True)
        ref = torch.tensor([.4,.6,1.])
        loss = objective('L11',v.square(),None,ref)
        torch.testing.assert_close(loss,v[2])
        loss.backward()
        torch.testing.assert_close(v.grad,torch.tensor([0.,0.,1.]))

    def test_variants(self):
        torch.set_num_threads(1)
        for m in TRAINED:
            model = factory(m)(target_scale=1.)
            self.assertEqual(model.target_scale.item(),1.)
            pred = model(torch.randn(8,2,400))
            self.assertEqual(pred.shape,(8,1))
            pred.square().mean().backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))

    def test_comparisons(self):
        rows = []
        for n,v in [('bham',['slow','fast']),('ultra',['slow','normal','fast'])]:
            values = {m:np.full((12,len(v)),1.+i) for i,m in enumerate([*TRAINED,'gtca_q','CNN-LSTM','CNN','MLP'])}
            rows.extend(summarize(n,values,v)[1])
            self.assertEqual(len(scale_tests(n,values,v)),3*(1+len(v)))
        adjust(rows)
        self.assertEqual(len(rows),7*(len(KINDS)*3+5))
        self.assertTrue(all(r['holm']<.05 for r in rows))
