import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.baseline_cseb_statistics import BASELINES, DEFAULT_LOSS, compare, measurements


class BaselineCSEB(unittest.TestCase):
    def test_percentages_use_ratios_of_group_means(self):
        single = np.array([[1., 4., 4.], [3., 4., 4.]])
        mse = np.array([[2., 4., 4.], [3., 4., 3.]])
        cseb = np.array([[1., 4., 4.], [3., 5., 4.]])
        stats = compare(single, mse, cseb)
        np.testing.assert_allclose(stats.increase, [[25, 0, -12.5], [0, 12.5, 0]])
        np.testing.assert_allclose(stats.ranges, [37.5, 12.5])
        self.assertAlmostEqual(stats.reduction, 100 * 2/3)
        with self.assertRaises(ValueError):
            compare(single, single, cseb)
        with self.assertRaises(ValueError):
            compare(single * 0, mse, cseb)

    def test_only_one_complete_paired_grid_is_accepted(self):
        controls = {m: (np.ones((1,2,3))*j, np.array([[[1.2]*3, [1.1]*3]])*j)
                    for j, m in enumerate(BASELINES, 1)}
        rows = [dict(dataset='bham', subject='B002', model=m, seed=k, speed=v,
                     step=50, rmse=(j+1)*(1+k/100), windows=50)
                for (j,m), k, v in product(enumerate(BASELINES), range(5), ['slow', 'fast'])]
        with patch('src.baseline_cseb_statistics.matrices', return_value=(['B002'], controls)), \
             patch('src.baseline_cseb_statistics.read_json',
                   return_value={'loss': DEFAULT_LOSS, 'metrics': 'digest'}), \
             patch('src.baseline_cseb_statistics.checked_csv') as load:
            load.return_value = rows[::-1]
            for stats in measurements(Path('.'), 'bham').values():
                np.testing.assert_allclose(stats.increase, [[20,10], [2,2]])
                self.assertAlmostEqual(stats.reduction, 100)
            for changed in (rows[:-1], rows+[rows[0]], [dict(rows[0], step=100)]+rows[1:],
                            [dict(rows[0], windows=55)]+rows[1:]):
                load.return_value = changed
                with self.assertRaises(ValueError):
                    measurements(Path('.'), 'bham')
