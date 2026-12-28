"""Compare three mixed-training losses against the same single-speed fits."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import SPEEDS
from .evaluation import holm, write_csv
from .gtca_ablation_evaluation import INCREMENT, METRICS, _increase, _paired_row
from .gtca_encoding_evaluation import KEYS, _add_p05, _subject_means, reference_metrics
from .gtca_loss_evaluation import _read


CONTRASTS = (('Full', 'Equal'), ('Equal', 'A4'), ('Full', 'A4'))
# Inference uses float32. Allow small replay rounding, then use the archived
# single-speed endpoints for all three losses, including relative changes.
REPLAY_TOL = 8 * np.finfo(np.float32).eps


def _load(run, experiment_root):
    paths = reference_metrics(experiment_root)
    full = _read(paths['Full'], KEYS)
    mse = _read(paths['A4'], KEYS)
    p05 = _read(paths['P05'], ('model', *KEYS))
    _add_p05(full, {k[1:]: r for k, r in p05.items() if k[0] == 'Full'}, 'Full')
    added = {k[1:]: r for k, r in p05.items() if k[0] == 'A6'}
    if any(k[1] != 'mixed' for k in added):
        raise ValueError('A6 archive must only contain mixed P05 fits')
    added.update({k: r for k, r in full.items() if k[0] == 'P05' and k[1] != 'mixed'})
    _add_p05(mse, added, 'A4')
    equal = _read(run/'Equal/subject_metrics.csv', KEYS)

    # _subject_means checks each 12 x 4 x 5 x 3 grid, including all test speeds,
    # and requires identical test sample counts and target RMS across methods.
    scope = {}
    means = {'Full': _subject_means(full, 'Full', scope)}
    keys = [k for k in full if k[1] != 'mixed']
    original = np.array([[float(full[k][m]) for m in METRICS] for k in keys])
    for label, rows in [('Equal', equal), ('A4', mse)]:
        means[label] = _subject_means(rows, label, scope)
        replay = np.array([[float(rows[k][m]) for m in METRICS] for k in keys])
        tol = REPLAY_TOL if label == 'Equal' else 0.
        same = np.isclose(replay, original, rtol=tol, atol=tol)
        if not same.all():
            i, j = np.argwhere(~same)[0]
            raise ValueError(f'{label} must share Full single-speed fits at {keys[i]} '
                             f'({METRICS[j]}: {replay[i, j]} vs {original[i, j]})')
        if not np.array_equal(original, replay):
            print(f'{label} single-speed replay max absolute error by {METRICS}: '
                  f'{np.max(np.abs(replay - original), axis=0)}. Using archived Full values.')
    return means


def _endpoints(means):
    summary, values = [], {}
    for label, matrix in means.items():
        for i, speed in enumerate(SPEEDS):
            row = dict(variant=label, test_speed=speed)
            paired = values[label, speed] = {}
            for j, metric in enumerate(METRICS):
                row[f'single_{metric}'] = float(means['Full'][:, i, i, j].mean())
                mixed = paired['mixed', metric] = matrix[:, -1, i, j]
                row[f'mixed_{metric}'] = float(mixed.mean())
            single = means['Full'][:, i, i, METRICS.index('rmse')]
            mixed = paired['mixed', 'rmse']
            paired['increment', 'rmse'] = mixed - single
            paired['percent', 'rmse'] = _increase(single, mixed)
            row[INCREMENT] = float((mixed - single).mean())
            row['rmse_increase_pct'] = _increase(single.mean(), mixed.mean())
            row['mean_subject_increase_pct'] = float(paired['percent', 'rmse'].mean())
            summary.append(row)
    return summary, values


def _statistics(values):
    tests, families = [], defaultdict(list)
    for reference, variant in CONTRASTS:
        for speed in SPEEDS:
            base, other = values[reference, speed], values[variant, speed]
            for (condition, metric), value in other.items():
                ref = base[condition, metric]
                delta = ref - value if metric == 'r2' else value - ref
                if condition == 'increment':
                    # The common single-speed term cancels exactly.
                    delta = other['mixed', 'rmse'] - base['mixed', 'rmse']
                row = dict(reference=reference, **_paired_row(variant, speed, condition, metric, delta),
                           reference_mean=float(ref.mean()), variant_mean=float(value.mean()))
                tests.append(row)
                families[row['family']].append(row)
    for members in families.values():
        for row, p in zip(members, holm([r['p_raw'] for r in members])):
            row.update(p_holm=p, significant=p < .05)
    return tests


def summarize_equal(run: Path, experiment_root: Path) -> list[Path]:
    """Pair the three loss contrasts within each of five nine-test Holm families."""
    paths = [run/'summary.csv', run/'paired_statistics.csv']
    if any(path.exists() for path in paths):
        raise FileExistsError(f'Evaluation files already exist in {run}')
    summary, values = _endpoints(_load(run, experiment_root))
    tests = _statistics(values)
    write_csv(paths[0], summary)
    write_csv(paths[1], tests)
    return paths
