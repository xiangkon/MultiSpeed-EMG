"""Score every frozen mixed-loss candidate against identical single-speed fits."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import SPEEDS, read_json, sha256
from .evaluation import holm, write_csv
from .gtca_ablation_evaluation import METRICS, _paired_row
from .gtca_encoding_evaluation import KEYS, _add_p05, _subject_means, reference_metrics
from .gtca_equal_evaluation import _endpoints, _load as _load_references
from .gtca_loss_evaluation import _read


def search_references(experiment_root: Path) -> dict[str, Path]:
    paths = reference_metrics(experiment_root)
    equal = experiment_root/'gtca_loss_comparison/gtca_equal_weights_12_v1_20261224'
    return {'Full': paths['Full'], 'Equal': equal/'Equal/subject_metrics.csv',
            'A4': paths['A4'], 'P05': paths['P05']}


def _load(run, experiment_root, keys):
    paths = search_references(experiment_root)
    # Reuse the loss comparison checks for shared fits, including the P05 archive.
    means = _load_references(paths['Equal'].parent.parent, experiment_root)
    full = _read(paths['Full'], KEYS)
    extra = _read(paths['P05'], ('model', *KEYS))
    _add_p05(full, {k[1:]: r for k, r in extra.items() if k[0] == 'Full'}, 'Full')
    singles = {k: r for k, r in full.items() if k[1] != 'mixed'}
    mixed_keys = full.keys() - singles.keys()
    scope = {}
    for label in keys:
        mixed = _read(run/label/'subject_metrics.csv', KEYS)
        if mixed.keys() != mixed_keys:
            raise ValueError(f'Expected only the complete 12-person mixed results for {label}')
        # Singles include all three test speeds and establish the frozen test scope.
        means[label] = _subject_means({**singles, **mixed}, label, scope)
    return means


def _summary(means):
    summary, values = _endpoints(means)
    groups = defaultdict(list)
    for row in summary:
        label, speed = row['variant'], row['test_speed']
        i = SPEEDS.index(speed)
        single = means['Full'][:, i, i, METRICS.index('rmse')]
        mixed = values[label, speed]['mixed', 'rmse']
        # The 10% boundary is inclusive. Compare unrounded RMSEs directly.
        row['n_subjects_le_10pct'] = int(np.count_nonzero(10 * mixed <= 11 * single))
        groups[label].append(row)
    for rows in groups.values():
        worst = max(row['rmse_increase_pct'] for row in rows)
        passed = all(10 * row['mixed_rmse'] <= 11 * row['single_rmse'] for row in rows)
        for row in rows:
            row.update(max_rmse_increase_pct=worst, all_speeds_le_10pct=passed)
    return summary, values


def _statistics(values, keys):
    tests, families = [], defaultdict(list)
    for label in keys:
        for speed in SPEEDS:
            base = values['Full', speed]
            for (condition, metric), other in values[label, speed].items():
                # Shared single-speed fits cancel in the absolute increment contrast.
                if condition == 'increment':
                    continue
                ref = base[condition, metric]
                delta = ref - other if metric == 'r2' else other - ref
                row = dict(reference='Full', **_paired_row(label, speed, condition, metric, delta),
                           reference_mean=float(ref.mean()), variant_mean=float(other.mean()))
                tests.append(row)
                families[row['family']].append(row)
    for group in families.values():
        for row, p in zip(group, holm([r['p_raw'] for r in group])):
            row.update(p_holm=p, significant=p < .05)
    return tests


def summarize_search(run: Path, experiment_root: Path, keys: list[str]) -> list[Path]:
    """Keep the supplied candidate order and correct each metric over candidates × speeds."""
    if (not keys or len(set(keys)) != len(keys) or set(keys) & {'Full', 'A4', 'Equal'}
            or any(not k or k in ('.', '..') or Path(k).name != k for k in keys)):
        raise ValueError('Expected distinct candidate names separate from the three references')
    paths = [run/'summary.csv', run/'paired_statistics.csv']
    if any(path.exists() for path in paths):
        raise FileExistsError(f'Evaluation files already exist in {run}')
    means = _load(run, experiment_root, keys)
    if list(keys) == ['L3', 'L4']:
        # Full in the final first-stage report denotes the selected interval loss.
        archive = run.parent/'gtca_parameter_free_loss_v1_20261224'
        record = read_json(archive/'manifest.json')
        filename = 'interval_mean/subject_metrics.csv'
        if (record['validation']['selected'] != 'interval_mean' or
                sha256(archive/filename) != record['evaluation_files'][filename]):
            raise ValueError('Invalid first-stage interval loss reference')
        means['Full'] = _load(archive, experiment_root, ['interval_mean'])['interval_mean']
        means['A5'] = means.pop('A4')
        del means['Equal']
    summary, values = _summary(means)
    tests = _statistics(values, keys)
    write_csv(paths[0], summary)
    write_csv(paths[1], tests)
    return paths
