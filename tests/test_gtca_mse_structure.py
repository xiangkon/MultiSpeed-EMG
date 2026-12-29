import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.gtca_ablations import array_hash, audit, loss
from src.gtca_mse_structure_report import APPENDIX, HEADING, insert_section
from src.gtca_mse_structure_stats import SPEEDS, _contrasts, _index


class MseStructureTest(unittest.TestCase):
    def test_weight_all_64_windows_and_pair_initial_schedule(self):
        errors = torch.tensor([1.]*21 + [2.]*21 + [4.]*22, requires_grad=True)
        value = loss('MSE', None, None, errors)
        self.assertAlmostEqual(value.item(), (21+21*4+22*16)/64)
        value.backward()
        torch.testing.assert_close(errors.grad, errors.detach()/32)
        draws = np.arange(16)
        plan = (draws, None, [0., 0.], [1., 1.])
        model = dict(group='A2', loss='MSE', subject='P02', seed=0,
                     schedule_sha256=array_hash(draws), steps=5000,
                     history=[[n,1.,1.,1.,1.,1.] for n in range(50,5001,50)],
                     selected_step=50, validation_mse=1.,
                     state_dict=dict(target_scale=torch.ones(1),emg_mean=torch.zeros(2),
                                     emg_scale=torch.ones(2)))
        # Tied validation scores select the first step. A2 is MSE only in this grid.
        args = (model,'P02',0,'A2',plan)
        self.assertEqual(audit(*args, expected_loss='MSE')[0], 50)
        with self.assertRaises(ValueError):
            audit(*args)
        model['selected_step'] = 100
        with self.assertRaises(ValueError):
            audit(*args, expected_loss='MSE')

    def test_structural_effect_and_interaction_are_paired_before_inference(self):
        cells = {}
        for ds, speeds in SPEEDS.items():
            n = 12 if ds == 'ultra' else 22
            for speed in speeds:
                x = np.zeros((2, 5, n, 3))
                # Different loss-specific Full baselines cancel in paired differences.
                x[1, :, :, :] = [4., 2., .25]
                x[0, 1] += [1., .5, -.25]
                x[1, 1] += [1.5, .25, -.25]
                cells[ds,speed] = x
        with patch('src.gtca_mse_structure_stats.SPEC',
                   {'statistics_seed':20261221, 'bootstrap':100}):
            _, tests, default = _contrasts(cells)
        self.assertEqual((len(tests),len(default)),(120,60))
        key = ('ultra','slow','A1')
        self.assertEqual(tests['mse','r2',*key].mean, .25)
        self.assertEqual(tests['interaction','r2',*key].p, 1.)
        self.assertEqual(tests['interaction','rmse',*key].mean, .5)
        self.assertEqual(tests['interaction','nrmse',*key].mean, -.25)
        self.assertEqual(tests['mse','rmse','bham','fast','A1'].adjusted, 20/2**21)
        self.assertEqual(tests['mse','rmse',*key].adjusted, 18/2**11)
        row = dict(dataset='ultra',subject='P02',seed=0,speed='fast',group='Full')
        with self.assertRaises(ValueError):
            _index([row, row], 2)

    def test_addition_preserves_other_content_and_rejects_collisions(self):
        for nl in ['\n','\r\n']:
            body = ('# Study'+nl+nl).encode('utf-8-sig')
            appendix = (APPENDIX+nl+'![](figures/plot.png)'+nl).encode()
            result = HEADING+'\n\nExample'
            output = insert_section(body+appendix,result)
            self.assertEqual(output, body+(result.replace('\n',nl)+nl*2).encode()+appendix)
            self.assertEqual(insert_section(output,result),output)
            with self.assertRaises(ValueError):
                insert_section(output,result+' changed')


if __name__ == '__main__':
    unittest.main()
