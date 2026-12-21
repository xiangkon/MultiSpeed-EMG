"""Matched GTCA-Net ablations on the frozen ULTra test windows."""

from pathlib import Path

import numpy as np

from .data import SPEEDS
from .evaluation import holm, write_csv
from .gtca_loss_evaluation import _checked_results
from .raw_ablation_evaluation import bootstrap_interval, wilcoxon_greater


VARIANTS = ('Full', 'A2', 'A3', 'A4', 'A6')
METRICS = ('rmse', 'nrmse', 'r2')
BOOTSTRAP = {'seed': 20261221, 'bootstrap_resamples': 10_000}


def _increase(single, mixed):
    if np.any(single <= 0):
        raise ValueError('RMSE increase requires positive single-speed RMSE')
    return 100 * (mixed - single) / single


def _paired_row(name, speed, condition, metric, delta):
    """Exact two-sided signed ranks, omitting zero differences from the test only."""
    w_plus, upper = wilcoxon_greater(delta)
    _, lower = wilcoxon_greater(-delta)
    low, high = bootstrap_interval(delta, BOOTSTRAP)
    return dict(variant=name, test_speed=speed, condition=condition, metric=metric,
                family=f'{condition}_{metric}', n_pairs=len(delta),
                n_positive=int((delta > 0).sum()), n_zero=int((delta == 0).sum()),
                mean_difference=float(delta.mean()), ci95_low=low, ci95_high=high,
                w_plus=w_plus, p_raw=min(1., 2 * min(upper, lower)))


def _by_subject(means, speed, subjects):
    values = {(label, metric): np.array([float(means[condition, speed, p][metric])
                                        for p in subjects])
              for label, condition in (('single', speed), ('mixed', 'mixed'))
              for metric in METRICS}
    values['increase', 'rmse_increase_pp'] = _increase(
        values['single', 'rmse'], values['mixed', 'rmse'])
    return values


def summarize(run: Path, folders: dict[str, Path]) -> list[Path]:
    """Compare each ablation to Full. Positive paired differences favor Full.

    Summary increases use the ratio of cohort means. Paired tests use the
    difference of each participant's two increases, in percentage points.
    """
    if set(folders) != set(VARIANTS):
        raise ValueError(f'Expected all planned GTCA variants: {VARIANTS}')
    summary, tests = [], []
    reference = {}
    for name in VARIANTS:
        folder = folders[name]
        if not (folder/'subject_metrics.csv').is_file():
            raise FileNotFoundError(folder/'subject_metrics.csv')
        matrix, means, scope = _checked_results(folder)
        if name == 'Full':
            full_scope = scope
            subjects = sorted({p for p, _ in scope})
        elif scope != full_scope:
            raise ValueError(f'Test subjects, counts or target RMS differ from Full for {name}')
        for speed in SPEEDS:
            row = dict(variant=name, test_speed=speed)
            for label, condition in (('single', speed), ('mixed', 'mixed')):
                for metric in METRICS:
                    row[f'{label}_{metric}'] = float(matrix[condition, speed][metric])
            row['rmse_increase_pct'] = _increase(row['single_rmse'], row['mixed_rmse'])
            summary.append(row)

            values = _by_subject(means, speed, subjects)
            if name == 'Full':
                reference[speed] = values
                continue
            for (condition, metric), value in values.items():
                base = reference[speed][condition, metric]
                if name == 'A6' and condition == 'single':
                    if not np.array_equal(value, base):
                        raise ValueError(f'A6 must share Full single-speed results: {speed}/{metric}')
                    continue
                delta = base - value if metric == 'r2' else value - base
                tests.append(_paired_row(name, speed, condition, metric, delta))

    for family in dict.fromkeys(r['family'] for r in tests):
        members = [r for r in tests if r['family'] == family]
        for row, p in zip(members, holm([r['p_raw'] for r in members])):
            row.update(p_holm=p, significant=p < .05)
    paths = [run/'summary.csv', run/'paired_statistics.csv']
    write_csv(paths[0], summary)
    write_csv(paths[1], tests)
    return paths
