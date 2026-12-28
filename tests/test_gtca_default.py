import unittest
from unittest.mock import patch

import torch

from scripts import ultra_speed_gtca_losses
from src.gtca_default import DEFAULTS, DEFAULT_LOSS, archived_loss, ARCHIVE_KEY, max_mean_relative_rmse
from src.gtca_default_training import run_default, run_path
from src.gtca_ablations import loss
from src.ultra_speed_decoding.l11_budget import objective


class DefaultGTCA(unittest.TestCase):
    def test_relative_loss_and_gradient(self):
        for values, refs in [([4., 9.], [2., 1.]), ([1., 4., 9.], [1., 1., 1.5])]:
            mse = torch.tensor(values, requires_grad=True)
            ref = torch.tensor(refs)
            r = mse.sqrt()/ref
            expected = (r.amax()+r.mean())/2
            for actual in (objective(DEFAULT_LOSS, r), max_mean_relative_rmse(mse, ref),
                           loss(DEFAULT_LOSS, mse, ref, None)):
                self.assertTrue(torch.equal(actual,expected))
                gradients = [torch.autograd.grad(t,mse,retain_graph=True)[0] for t in (actual,expected)]
                self.assertTrue(torch.equal(*gradients))

    def test_defaults_and_archive(self):
        self.assertEqual(DEFAULT_LOSS,'max_mean_relative_rmse')
        self.assertEqual(DEFAULTS['updates'],5000)
        self.assertEqual(DEFAULTS['target_scale_rad_s'],1)
        self.assertEqual(archived_loss(ARCHIVE_KEY),DEFAULT_LOSS)
        self.assertEqual(archived_loss('MSE'),'MSE')
        self.assertEqual(loss('MSE',None,None,torch.tensor([1.,3.])).item(),5.)

    @patch('src.gtca_default_training.train')
    def test_mixed_entry_points(self, train):
        ultra_speed_gtca_losses.main('probe',1,True)
        train.assert_called_once_with(run_path('ultra','probe'),'ultra',True)
        train.reset_mock()
        run_default('bham','probe',check=True)
        train.assert_called_once_with(run_path('bham','probe'),'bham',True)
        with self.assertRaises(ValueError):
            run_path('bham','../escape')
