"""Match each CSEB test score to the same decoder's direct rad/s 5k controls."""
from itertools import product
from typing import NamedTuple

import numpy as np

from src.gtca_baseline_statistics import (
    BASELINES, BHAM, SPEEDS, checked_csv, matrices, read_json,
)
from src.gtca_default import DEFAULT_LOSS


class Comparison(NamedTuple):
    single: np.ndarray
    mixed: np.ndarray
    increase: np.ndarray
    ranges: np.ndarray
    reduction: float


def compare(single, mse, cseb):
    """Input matrices contain participant means over seeds, with speeds in columns."""
    values = np.stack([single, mse, cseb])
    if values.ndim != 3 or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError('Expected positive finite participant-by-speed RMSE')
    means = values.mean(axis=1)
    increase = 100 * (means[1:] / means[0] - 1)
    ranges = np.ptp(increase, axis=1)
    if ranges[0] <= 0:
        raise ValueError('Relative reduction requires a nonzero MSE range')
    return Comparison(means[0], means[1:], increase, ranges, 100 * (1 - ranges[1]/ranges[0]))


def measurements(run, dataset):
    people, controls = matrices(dataset, BHAM/'bham_direct_baselines_5k_v1_20261228')
    speeds = SPEEDS[dataset]
    rows, counts, steps = {}, {}, {}
    for folder in (['ultra', 'ultra_mlp'] if dataset == 'ultra' else ['bham']):
        path = run/folder
        meta = read_json(path/'manifest.json')
        if meta['loss'] != DEFAULT_LOSS:
            raise ValueError(path)
        evaluation = meta if folder == 'ultra_mlp' else read_json(path/'evaluation.json')
        for row in checked_csv(path/'metrics.csv', evaluation['metrics']):
            m, s, v, k = row['model'], row['subject'], row['speed'], int(row['seed'])
            n, step = int(row['windows']), int(row['step'])
            if (row['dataset'] != dataset or (m,s,v,k) in rows or n < 1
                    or counts.setdefault((s,v), n) != n or step not in range(50, 5001, 50)
                    or steps.setdefault((m,s,k), step) != step):
                raise ValueError((folder, row))
            rows[m,s,v,k] = float(row['rmse'])
    if rows.keys() != set(product(BASELINES, people, speeds, range(5))):
        raise ValueError(f'Incomplete or extra {dataset} CSEB test records')
    result = {}
    for m in BASELINES:
        single, mse = controls[m]
        cseb = np.array([[[rows[m,s,v,k] for k in range(5)] for v in speeds]
                         for s in people]).mean(axis=2)
        result[m] = compare(single[:,:,0], mse[:,:,0], cseb)
    return result
