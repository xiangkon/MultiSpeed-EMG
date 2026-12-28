"""Paired GTCA encoder and readout comparisons on the frozen P02–P13 trials."""

from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path

import numpy as np

from .cohort import SUBJECTS
from .data import SPEEDS
from .evaluation import holm, write_csv
from .gtca_ablation_evaluation import INCREMENT, METRICS, _increase, _paired_row
from .gtca_loss_evaluation import _read


VARIANTS = ('Full', 'A1', 'A2', 'A3', 'A4', 'Mean')
DIRECT = (('A1', 'A2'), ('Mean', 'A3'))
KEYS = ('subject', 'condition', 'seed', 'test_speed')
CONDITIONS = (*SPEEDS, 'mixed')
SEEDS = tuple(map(str, range(5)))


def reference_metrics(experiment_root: Path) -> dict[str, Path]:
    """Archived inputs by new analysis label. A2 and the P05 Mean fits are new."""
    losses = experiment_root/'gtca_loss_comparison/gtca_loss_comparison_v1_20261221'
    readouts = experiment_root/'gtca_readouts/gtca_readouts_v1_20261221'
    return {
        'Full': losses/'group_rmse/subject_metrics.csv',
        'A1': experiment_root/'gtca_ablations/gtca_no_channel_12_v1_20261222/subject_metrics.csv',
        'A3': readouts/'A4c/subject_metrics.csv',
        'A4': losses/'mse/subject_metrics.csv',
        'Mean': readouts/'A4b/subject_metrics.csv',
        'P05': experiment_root/'first_stage_p05/p05_12_v1_20261222/p05_metrics.csv',
    }


def _load(run, paths):
    """Join archived and new metrics before any participant or cohort averaging."""
    rows = {v: _read(paths[v], KEYS) for v in VARIANTS if v != 'A2'}
    rows['A2'] = _read(run/'A2/subject_metrics.csv', KEYS)
    p05 = _read(paths['P05'], ('model', *KEYS))
    # P05 uses historical labels. Only A6 mixed training differs from Full.
    for variant, model in [('Full', 'Full'), ('A3', 'A4'), ('A4', 'A6')]:
        added = {key[1:]: r for key, r in p05.items() if key[0] == model}
        if variant == 'A4':
            if any(k[1] != 'mixed' for k in added):
                raise ValueError('A6 archive must only contain mixed P05 fits')
            added.update({k: r for k, r in rows['Full'].items() if k[0] == 'P05' and k[1] != 'mixed'})
        _add_p05(rows[variant], added, variant)
    _add_p05(rows['Mean'], _read(run/'Mean/subject_metrics.csv', KEYS), 'Mean')
    return rows


def _add_p05(archived, added, variant):
    expected = set(product(['P05'], CONDITIONS, SEEDS, SPEEDS))
    if added.keys() != expected or archived.keys() & expected:
        raise ValueError(f'Duplicate or incomplete P05 metrics for {variant}')
    archived.update(added)


def _subject_means(rows, variant, scope):
    keys = list(product(SUBJECTS, CONDITIONS, SEEDS, SPEEDS))
    if rows.keys() != set(keys):
        raise ValueError(f'Incomplete or unexpected subject, condition, seed or speed for {variant}')
    values = []
    for k in keys:
        row = rows[k]
        person, _, _, speed = k
        count, rms = int(row['sample_count']), float(row['target_rms'])
        n, target = scope.setdefault((person, speed), (count, rms))
        if (count < 1 or not np.isfinite(rms) or rms <= 0 or count != n or
                not isclose(rms, target, rel_tol=1e-12)):
            raise ValueError(f'Inconsistent test scope for {variant} at {k}')
        metrics = tuple(float(row[m]) for m in METRICS)
        rmse, nrmse, r2 = metrics
        if (not np.isfinite(metrics).all() or rmse < 0 or r2 > 1 or
                not isclose(nrmse, rmse / rms, rel_tol=1e-10, abs_tol=1e-12)):
            raise ValueError(f'Invalid metrics for {variant} at {k}')
        values.append(metrics)
    shape = (len(SUBJECTS), len(CONDITIONS), len(SEEDS), len(SPEEDS), len(METRICS))
    return np.asarray(values).reshape(shape).mean(axis=2)


def _endpoints(rows):
    scope, values, summary = {}, {}, []
    for variant in VARIANTS:
        means = _subject_means(rows[variant], variant, scope)
        if variant == 'A4':
            for k, row in rows[variant].items():
                if k[1] != 'mixed' and any(float(row[m]) != float(rows['Full'][k][m]) for m in METRICS):
                    raise ValueError(f'A4 must share Full single-speed fits at {k}')
        for i, speed in enumerate(SPEEDS):
            trial = dict(variant=variant, test_speed=speed)
            paired = values[variant, speed] = {}
            for label, condition in [('single', i), ('mixed', -1)]:
                for j, metric in enumerate(METRICS):
                    x = paired[label, metric] = means[:, condition, i, j]
                    trial[f'{label}_{metric}'] = float(x.mean())
            single, mixed = paired['single', 'rmse'], paired['mixed', 'rmse']
            paired['increment', 'rmse'] = mixed - single
            paired['percent', 'rmse'] = _increase(single, mixed)
            trial[INCREMENT] = float((mixed - single).mean())
            trial['rmse_increase_pct'] = _increase(single.mean(), mixed.mean())
            trial['mean_subject_increase_pct'] = float(paired['percent', 'rmse'].mean())
            summary.append(trial)
    return summary, values


def _statistics(values):
    """Positive differences favor the reference. Keep Holm scopes separate."""
    tests, families = [], defaultdict(list)
    pairs = [('Full', v) for v in VARIANTS[1:]] + list(DIRECT)
    for reference, variant in pairs:
        for speed in SPEEDS:
            for (condition, metric), value in values[variant, speed].items():
                if variant == 'A4' and condition == 'single':
                    continue
                base = values[reference, speed][condition, metric]
                delta = base - value if metric == 'r2' else value - base
                row = dict(reference=reference, **_paired_row(variant, speed, condition, metric, delta),
                           reference_mean=float(base.mean()), variant_mean=float(value.mean()),
                           p_holm_main=None, p_holm_expanded=None, p_holm_direct=None)
                tests.append(row)
                if reference == 'Full':
                    families['expanded', reference, row['family']].append(row)
                    if variant != 'Mean':
                        families['main', reference, row['family']].append(row)
                else:
                    families['direct', reference, row['family']].append(row)
    for (analysis, _, _), members in families.items():
        for row, p in zip(members, holm([r['p_raw'] for r in members])):
            row[f'p_holm_{analysis}'] = p
    return tests


def summarize_encoding(run: Path, experiment_root: Path) -> list[Path]:
    """Report participant-paired effects for four controls, adding Mean for sensitivity."""
    paths = [run/'summary.csv', run/'paired_statistics.csv']
    if any(p.exists() for p in paths):
        raise FileExistsError(f'Evaluation files already exist in {run}')
    summary, values = _endpoints(_load(run, reference_metrics(experiment_root)))
    tests = _statistics(values)
    write_csv(paths[0], summary)
    write_csv(paths[1], tests)
    return paths
