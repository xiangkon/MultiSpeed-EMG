"""Participant-paired Baetens RF/BF inference, including slow-speed penalties."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from src.k2muse_speed_decoding.evaluation import (
    Analysis as PairedAnalysis, CONDITIONS, LABELS, METRICS, MODELS, NAMES,
    _interval, _sign_flip, holm,
)
from .data import CHANNELS, COHORT, SPEEDS


SEEDS = tuple(range(5))


def _records(path):
    """An official run must be complete. A standalone CSV can also be audited."""
    path = Path(path)
    if path.is_dir():
        info = json.loads((path / 'manifest.json').read_text(encoding='utf-8-sig'))
        if info.get('status') != 'complete':
            raise ValueError(f"Cannot report an incomplete Baetens run (status={info.get('status')})")
        path = path / 'metrics.csv'
        expected = dict(subjects=list(COHORT), seeds=list(SEEDS), channels=list(CHANNELS),
                        models=list(MODELS), conditions=list(CONDITIONS), updates=5000,
                        fits=len(COHORT)*len(SEEDS)*len(MODELS)*len(CONDITIONS))
        for field, value in expected.items():
            if info.get(field) != value:
                raise ValueError(f'Unexpected Baetens run manifest field {field}')
        if info.get('metrics_sha256') != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError('Baetens metrics.csv differs from the completed run')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def _matrix(rows):
    """Require all fits and matched holdouts before making any comparison."""
    axes = (SEEDS, COHORT, MODELS, CONDITIONS, SPEEDS)
    shape = tuple(map(len, axes))
    values = np.empty((*shape, len(METRICS)))
    windows = np.zeros(shape, dtype=int)
    for row in rows:
        try:
            speed = row.get('speed', row.get('test_speed'))
            key = (int(row['seed']), row['subject'], row['model'], row['condition'], speed)
            idx = tuple(axis.index(k) for axis, k in zip(axes, key))
            count = int(row['windows'])
            scores = np.asarray([float(row[m]) for m in METRICS])
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f'Invalid Baetens test record: {exc}') from exc
        if windows[idx]:
            raise ValueError(f'Duplicate Baetens test record {key}')
        if (count <= 0 or not np.isfinite(scores).all() or min(scores[:2]) <= 0
                or scores[3] < 0 or abs(scores[4]) > 1 + 1e-12):
            raise ValueError(f'Invalid Baetens metric or sample count {key}')
        windows[idx] = count
        values[idx] = scores
    if not windows.all():
        raise ValueError(f'Incomplete Baetens metrics: {np.count_nonzero(windows)}/{windows.size}')
    if not np.all(windows == windows[:1, :, :1, :1]):
        raise ValueError('Inconsistent test window count across paired fits')
    rms = values[..., 0] / values[..., 1]
    if not np.allclose(rms, rms[:1, :, :1, :1], rtol=1e-7, atol=1e-10):
        raise ValueError('Inconsistent target RMS across paired fits')
    return values


def _contrasts(x):
    """Columns are slow, slow minus normal and slow minus fast."""
    return np.concatenate((x[..., :1], x[..., :1] - x[..., 1:]), axis=-1)


def _positive_worst(x):
    """Strictly positive slow penalty, strictly larger than both other penalties."""
    return np.all(_contrasts(x) > 0, axis=-1)


def _mean_test(delta, draws):
    p, p_two = _sign_flip(delta)
    return dict(mean=delta.mean(), ci=_interval(delta, draws), positive=int((delta > 0).sum()),
                p=p, p_two=p_two)


def _adjust(rows):
    for column in ('p', 'p_two'):
        for row, adjusted in zip(rows, holm([r[column] for r in rows])):
            row[column + '_holm'] = adjusted


class Analysis(PairedAnalysis):
    """K2MUSE paired endpoints plus within-model comparisons across test speeds.

    slow[m]['group'] uses ratios of cohort means, with the ratio recomputed in
    each paired bootstrap draw. Sign flips concern the *mean of person-level
    contrasts* ('relative' in percentage points or 'absolute' in rad/s).
    The three comparisons in each family follow _contrasts. Seed summaries
    are descriptive only, and retain the slow, normal, fast column order.
    """

    def __init__(self, rows):
        values = _matrix(rows)
        self.people, self.seeds = COHORT, SEEDS
        super().__init__(values.mean(axis=0))
        # Average people separately for each seed. Only the shared person axis
        # is resampled below, after first averaging seeds within each person.
        by_seed = values[..., 0].mean(axis=1)
        ix = np.arange(len(SPEEDS))
        single, mixed = by_seed[:, :, ix, ix], by_seed[:, :, -1]
        seed_group = 100 * (mixed / single - 1)
        seed_absolute = mixed - single
        rates = 100 * (self.mixed[self.draws].mean(axis=1) / self.single[self.draws].mean(axis=1) - 1)
        group_ci = np.quantile(_contrasts(rates), [.025, .975], axis=0)
        group = _contrasts(self.group)
        self.slow = []
        for m in range(len(MODELS)):
            rel, inc = self.individual[:, m], self.increment[:, m]
            over_ten = (10 * self.mixed[:, m, 0] - 11 * self.single[:, m, 0]) / 10
            self.slow.append(dict(
                group=[dict(mean=x, ci=group_ci[:, m, j]) for j, x in enumerate(group[m])],
                relative=[_mean_test(d, self.draws) for d in _contrasts(rel).T],
                absolute=[_mean_test(d, self.draws) for d in _contrasts(inc).T],
                threshold=_mean_test(over_ten, self.draws),
                group_worst=bool(_positive_worst(self.group[m])),
                relative_n=int(_positive_worst(rel).sum()),
                absolute_n=int(_positive_worst(inc).sum()),
                seed_group=seed_group[:, m], seed_absolute=seed_absolute[:, m],
                seed_group_n=int(_positive_worst(seed_group[:, m]).sum()),
                seed_absolute_n=int(_positive_worst(seed_absolute[:, m]).sum()),
            ))
        # Three within-model comparisons × four models per scale. The four
        # pre-existing >10% tests remain a separate family.
        for kind in ('relative', 'absolute'):
            _adjust([row for model in self.slow for row in model[kind]])
        _adjust([model['threshold'] for model in self.slow])


def analyze(run):
    """Analyze a completed run directory, metrics CSV or iterable of metric rows."""
    return Analysis(_records(run) if isinstance(run, (str, Path)) else run)
