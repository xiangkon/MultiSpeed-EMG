import unittest
import torch
from src.gtca_shared_training import balance, objective


class SharedObjectives(unittest.TestCase):
    def test_values_and_gradients(self):
        for n in (2,3):
            r = torch.tensor([1.,3.,2.][:n],requires_grad=True)
            a = torch.tensor([2.,3.,5.][:n])
            b = torch.tensor([1.,2.,4.][:n])
            alpha = ((a-a.mean()).square().mean().sqrt()+a.mean())
            expected = [(r/a.sqrt()).mean(),(r/a.pow(1-a.mean()/alpha)).mean(),
                        (r/b).mean(),(r/b).square().mean(),(r/b).max()]
            for i,ref in enumerate(expected,7):
                value = objective(f'L{i}',r.square(),a,b)
                torch.testing.assert_close(value,ref)
                torch.testing.assert_close(torch.autograd.grad(value,r)[0],torch.autograd.grad(ref,r)[0])

    def test_all_parameter_gradients(self):
        x,y = torch.tensor([2.,3.],requires_grad=True),torch.tensor(1.,requires_grad=True)
        losses = torch.stack([x[0]+2*y,x[1]-y,3*x[1]+4*y])
        norm = torch.tensor([5.,2.,25.]).sqrt()
        weights = norm.reciprocal()/norm.reciprocal().sum()
        expected = torch.autograd.grad((weights*losses).sum(),(x,y),retain_graph=True)
        _,w,h = balance(losses,(x,y))
        torch.testing.assert_close(w,weights)
        torch.testing.assert_close(h,norm)
        torch.testing.assert_close(x.grad,expected[0])
        torch.testing.assert_close(y.grad,expected[1])
        self.assertFalse(w.requires_grad)
