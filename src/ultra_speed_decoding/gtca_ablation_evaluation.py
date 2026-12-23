"""GTCA-Net ablations, joint stem and readouts on the frozen ULTra test windows."""

from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from .data import SPEEDS
from .evaluation import holm, write_csv
from .gtca_loss_evaluation import _checked_results, _read


VARIANTS = ('Full', 'A2', 'A3', 'A4', 'A6')
JOINT_VARIANTS = ('Full', 'A1', 'A2', 'A3', 'A4', 'A6')
READOUT_VARIANTS = ('Full', 'A4a', 'A4b', 'A4c')
CONTRASTS = (('Full', 'A4a'), ('Full', 'A4b'), ('Full', 'A4c'),
             ('A4a', 'A4b'), ('A4b', 'A4c'))
METRICS = ('rmse', 'nrmse', 'r2')
INCREMENT = 'rmse_increment_rad_s'
BOOTSTRAP = {'seed': 20261221, 'bootstrap_resamples': 10_000}


def wilcoxon_greater(differences):
    """Enumerate sign assignments using doubled ranks to preserve half-rank ties."""
    nonzero = differences[differences != 0]
    if not len(nonzero):
        return 0., 1.
    ranks = np.rint(2 * rankdata(np.abs(nonzero), method='average')).astype(int)
    observed = ranks[nonzero > 0].sum()
    signs = np.asarray(list(product((0, 1), repeat=len(ranks))))
    return observed / 2, float(np.mean(signs @ ranks >= observed))


def bootstrap_interval(delta, spec):
    rng = np.random.default_rng(spec['seed'])
    samples = rng.choice(delta, (spec['bootstrap_resamples'], len(delta)))
    return np.quantile(samples.mean(axis=1), [.025, .975])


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


def _single_seeds(path, scope):
    """Verify every seed trial before comparing the shared single-speed fits."""
    rows = _read(path, ('condition', 'test_speed', 'subject', 'seed'))
    singles = {}
    for key, row in rows.items():
        condition, speed, person, _ = key
        count, rms = scope[person, speed]
        if int(row['sample_count']) != count or not np.isclose(
                float(row['target_rms']), rms, rtol=1e-12, atol=1e-12):
            raise ValueError(f'Inconsistent seed trial in {path}: {key}')
        if condition == speed:
            singles[key] = tuple(float(row[m]) for m in METRICS)
    return singles


def _endpoints(name, speed, matrix, means, subjects, joint):
    """Report ratios of cohort means, but pair the individual ratios for tests."""
    row = dict(variant=name, test_speed=speed)
    values = {}
    for label, condition in (('single', speed), ('mixed', 'mixed')):
        for metric in METRICS:
            row[f'{label}_{metric}'] = float(matrix[condition, speed][metric])
            values[label, metric] = np.array([float(means[condition, speed, p][metric]) for p in subjects])
    row['rmse_increase_pct'] = _increase(row['single_rmse'], row['mixed_rmse'])
    single, mixed = values['single', 'rmse'], values['mixed', 'rmse']
    values['increase', 'rmse_increase_pp'] = _increase(single, mixed)
    if joint:
        row[INCREMENT] = row['mixed_rmse'] - row['single_rmse']
        values['increment', INCREMENT] = mixed - single
    return row, values


def _collect(folders, variants, joint):
    summary, values = [], {}
    for name in variants:
        folder = folders[name]
        seed_path = folder/'subject_metrics.csv'
        if not seed_path.is_file():
            raise FileNotFoundError(seed_path)
        matrix, means, scope = _checked_results(folder)
        singles = _single_seeds(seed_path, scope) if joint else None
        if name == 'Full':
            full_scope, full_singles = scope, singles
            subjects = sorted({p for p, _ in scope})
        elif scope != full_scope:
            raise ValueError(f'Test subjects, counts or target RMS differ from Full for {name}')
        elif name == 'A6' and singles != full_singles:
            raise ValueError('A6 must share Full single-speed results for every seed')
        for speed in SPEEDS:
            row, values[name, speed] = _endpoints(name, speed, matrix, means, subjects, joint)
            summary.append(row)
    return summary, values


def _compare(run, folders, variants, *, joint=False, contrasts=None):
    """Positive differences favor each reference. Correct within each condition and metric."""
    summary, values = _collect(folders, variants, joint)
    pairs = contrasts or [('Full', name) for name in variants if name != 'Full']
    tests, families = [], defaultdict(list)
    for reference, variant in pairs:
        for speed in SPEEDS:
            for (condition, metric), value in values[variant, speed].items():
                base = values[reference, speed][condition, metric]
                if variant == 'A6' and condition == 'single':
                    if not joint and not np.array_equal(value, base):
                        raise ValueError(f'A6 must share Full single-speed results: {speed}/{metric}')
                    continue
                delta = base - value if metric == 'r2' else value - base
                row = _paired_row(variant, speed, condition, metric, delta)
                if contrasts:
                    row = dict(reference=reference, **row)
                tests.append(row)
                families[row['family']].append(row)

    for members in families.values():
        for row, p in zip(members, holm([r['p_raw'] for r in members])):
            row.update(p_holm=p, significant=p < .05)
    paths = [run/'summary.csv', run/'paired_statistics.csv']
    write_csv(paths[0], summary)
    write_csv(paths[1], tests)
    return paths


def summarize(run: Path, folders: dict[str, Path]) -> list[Path]:
    """Compare the original four ablations to Full."""
    if set(folders) != set(VARIANTS):
        raise ValueError(f'Expected all planned GTCA variants: {VARIANTS}')
    return _compare(run, folders, VARIANTS)


def summarize_joint(run: Path, folders: dict[str, Path]) -> list[Path]:
    """Include A1, verify shared fits by seed and compare signed RMSE increments."""
    if set(folders) != set(JOINT_VARIANTS):
        raise ValueError(f'Expected all six GTCA configurations: {JOINT_VARIANTS}')
    return _compare(run, folders, JOINT_VARIANTS, joint=True)


def summarize_readouts(run: Path, folders: dict[str, Path]) -> list[Path]:
    """Use an explicit reference column for the five pairwise readout contrasts."""
    if set(folders) != set(READOUT_VARIANTS):
        raise ValueError(f'Expected all four GTCA readouts: {READOUT_VARIANTS}')
    return _compare(run, folders, READOUT_VARIANTS, contrasts=CONTRASTS)
