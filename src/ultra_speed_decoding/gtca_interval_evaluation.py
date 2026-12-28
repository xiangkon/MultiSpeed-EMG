"""Evaluate interval-mean GTCA and the five paired controls from Table 2."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from .cohort import SUBJECTS
from .data import SPEEDS
from .evaluation import holm, write_csv
from .gtca_ablation_evaluation import BOOTSTRAP, INCREMENT, METRICS, _increase, _paired_row
from .gtca_encoding_evaluation import _subject_means


VARIANTS = ('Full', 'A1', 'A2', 'A3', 'A4', 'A5')


def _endpoints(rows):
    """Average each person's five seeds before forming paired differences or ratios."""
    if set(rows) != set(VARIANTS):
        raise ValueError(f'Expected interval-mean GTCA controls {VARIANTS}')
    scope, values, summary = {}, {}, []
    # The same participant draws are used for both terms in a ratio of group means.
    draws = np.random.default_rng(BOOTSTRAP['seed']).choice(
        len(SUBJECTS), size=(BOOTSTRAP['bootstrap_resamples'], len(SUBJECTS)))
    for variant in VARIANTS:
        means = _subject_means(rows[variant], variant, scope)
        if variant == 'A5':
            for k, row in rows[variant].items():
                if k[1] != 'mixed' and any(float(row[m]) != float(rows['Full'][k][m]) for m in METRICS):
                    raise ValueError(f'A5 must share Full single-speed fits at {k}')
        for i, speed in enumerate(SPEEDS):
            record = dict(variant=variant, test_speed=speed)
            paired = values[variant, speed] = {}
            samples = {}
            for label, condition in [('single', i), ('mixed', -1)]:
                for j, metric in enumerate(METRICS):
                    samples[f'{label}_{metric}'] = paired[label, metric] = means[:, condition, i, j]
            single, mixed = samples['single_rmse'], samples['mixed_rmse']
            samples[INCREMENT] = paired['increment', 'rmse'] = mixed - single
            record.update({name: float(x.mean()) for name, x in samples.items()})
            record['rmse_increase_pct'] = _increase(single.mean(), mixed.mean())
            samples['mean_subject_increase_pct'] = paired['percent', 'rmse'] = _increase(single, mixed)
            record['mean_subject_increase_pct'] = float(samples['mean_subject_increase_pct'].mean())
            boot = {name: x[draws].mean(axis=1) for name, x in samples.items()}
            boot['rmse_increase_pct'] = _increase(boot['single_rmse'], boot['mixed_rmse'])
            for name, distribution in boot.items():
                record[f'{name}_ci95_low'], record[f'{name}_ci95_high'] = np.quantile(
                    distribution, [.025, .975])
            summary.append(record)
    return summary, values


def _statistics(values):
    """Correct each endpoint across variants and speeds. Positive effects favor Full."""
    tests, families = [], defaultdict(list)
    for variant in VARIANTS[1:]:
        for speed in SPEEDS:
            full, other = values['Full', speed], values[variant, speed]
            for (condition, metric), x in other.items():
                if variant == 'A5' and condition == 'single':
                    continue
                base = full[condition, metric]
                delta = base - x if metric == 'r2' else x - base
                if variant == 'A5' and condition == 'increment':
                    # The shared single fits cancel. Keep the paired differences exact.
                    delta = other['mixed', 'rmse'] - full['mixed', 'rmse']
                row = dict(reference='Full', **_paired_row(variant, speed, condition, metric, delta),
                           reference_mean=float(base.mean()), variant_mean=float(x.mean()))
                tests.append(row)
                families[row['family']].append(row)
    for members in families.values():
        for row, p in zip(members, holm([r['p_raw'] for r in members])):
            row.update(p_holm=p, significant=p < .05)
    return tests


def summarize_interval(run: Path, rows: dict[str, dict]) -> list[Path]:
    """Write 18 summary rows and 111 two-sided comparisons in eight Holm families."""
    paths = [run/'summary.csv', run/'paired_statistics.csv']
    if any(path.exists() for path in paths):
        raise FileExistsError(f'Evaluation files already exist in {run}')
    summary, values = _endpoints(rows)
    tests = _statistics(values)
    write_csv(paths[0], summary)
    write_csv(paths[1], tests)
    return paths
