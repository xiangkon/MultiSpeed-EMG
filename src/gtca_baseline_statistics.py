"""Paired, direct rad/s comparisons of the 5k GTCA ablations and baselines."""
import csv
from collections import defaultdict
from itertools import product

import numpy as np

from src.bham_speed_decoding.analysis import signed_rank, holm
from src.ultra_speed_decoding.data import (ROOT, configured_path, load_features,
                                           read_json, sha256, verify_dataset)
from src.ultra_speed_decoding.direct_report import _check_run
from src.ultra_speed_decoding.raw_sat_study import array_hash


ULTRA = ROOT/'outputs/ULTra-MoCap/speed_decoding/experiments/direct_rad_s/direct_v1_20261225_1429'
BHAM = ROOT/'outputs/BHaM_2026/speed_decoding'
ABLATION = ROOT/'outputs/gtca_l13_ablations/l13_5k_v1_20261226'
SINGLES = BHAM/'bham_direct_singles_v1_20261226'
BASELINES = ('cnn_lstm', 'cnn', 'mlp')
GROUPS = ('Full', 'A5', *BASELINES)
METRICS = ('rmse', 'nrmse', 'r2')
BALANCE = ('max', 'mean', 'range')
SPEEDS = {'ultra': ('slow', 'normal', 'fast'), 'bham': ('slow', 'fast')}


def checked_csv(path, digest):
    if sha256(path) != digest:
        raise ValueError(f'File changed: {path}')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def direct_ultra(people, samples):
    source = ROOT/'datasets/ULTra-MoCap/dataset_config.json'
    config = read_json(source)
    motion = config['effective_motion']
    if (motion['review_status'] != 'confirmed' or set(config['excluded_subjects']) != {'P01'}
            or set(motion['subjects']) != set(people)
            or people != [f'P{i:02d}' for i in range(2, 14)]):
        raise ValueError('Changed ULTra motion ranges or participant set')
    wave = read_json(ULTRA/'manifest.json')
    mlp = read_json(ULTRA/'mlp/manifest.json')
    path = configured_path(wave['dataset_manifest'])
    data = verify_dataset(path)
    if data['source_dataset_config_sha256'] != sha256(source) or data['subjects'] != people:
        raise ValueError('Motion ranges do not match the cached ULTra dataset')
    for s, v in product(people, SPEEDS['ultra']):
        test = load_features(path, data, s, v, 'test')
        if array_hash(test['time'], test['y']) != samples[f'ultra/{s}/{v}']:
            raise ValueError(f'ULTra test timestamps or targets changed: {s} {v}')
    digest = sha256(path)
    _check_run(wave, 'ultra_direct_rad_s_v1', digest)
    _check_run(mlp, 'ultra_speed_mlp_direct_rad_s_v1', digest)
    for m in ('gtca', *BASELINES):
        if m in ('cnn_lstm', 'cnn') and wave['training_options'][m]['trial_loss'] is not None:
            raise ValueError('Expected ordinary MSE')
        f = f'{m}/subject_metrics.csv'
        h = (mlp['evaluation_files']['subject_metrics.csv'] if m == 'mlp'
             else wave['evaluation_files'][f])
        for r in checked_csv(ULTRA/f, h):
            v, c = r['test_speed'], r['condition']
            if r['speed_bin'] == 'all' and (v == c or (m != 'gtca' and c == 'mixed')):
                yield m, c, v, r


def direct_bham(run, people, samples):
    for path in (SINGLES, run):
        cfg = read_json(path/'manifest.json')['config']
        if (cfg['subjects'] != people or len(people) != 22 or cfg['seeds'] != list(range(5))
                or cfg['target_scale_rad_s'] != 1 or cfg['updates'] != 5000):
            raise ValueError('BHaM protocol mismatch')
        evaluation = read_json(path/'evaluation.json')
        if path == run:
            expected = {k: h for k, h in samples.items() if k.startswith('bham/')}
            if evaluation['test_samples'] != expected or len(expected) != 44:
                raise ValueError('BHaM test timestamps or targets changed')
        for r in checked_csv(path/'metrics.csv', evaluation['metrics']):
            v = r['speed']
            yield r.get('model', 'gtca'), r.get('condition', v), v, r


def matrices(name, run):
    """Return per-subject seed means for each speed, checking scope before aggregation."""
    metadata = read_json(ABLATION/'manifest.json')
    check = read_json(ABLATION/'evaluation.json')
    people = metadata['configs'][name]['subjects']
    speeds = SPEEDS[name]
    singles, mixed, scope = {}, {}, {}

    def add(dest, model, v, row):
        person, seed = row['subject'], int(row['seed'])
        key = (model, person, v, seed)
        n = int(row.get('windows', row.get('sample_count')))
        r, z, r2 = vals = tuple(float(row[m]) for m in METRICS)
        if (key in dest or not np.isfinite(vals).all() or min(r, z) <= 0 or r2 >= 1
                or n < 1 or ('step' in row and int(row['step']) not in range(50, 5001, 50))):
            raise ValueError(key)
        # Check the target RMS and variation independently from the stored metrics.
        stats = (n, r/z, r**2/(1-r2))
        expected = scope.setdefault((person, v), stats)
        np.testing.assert_allclose(stats, expected, rtol=1e-8, atol=1e-10, err_msg=str(key))
        dest[key] = vals

    for r in checked_csv(ABLATION/'metrics.csv', check['outputs']['metrics.csv']):
        if r['dataset'] == name and r['group'] in ('Full', 'A5'):
            add(mixed, r['group'], r['speed'], r)
    grid = (direct_ultra(people, check['test_samples']) if name == 'ultra'
            else direct_bham(run, people, check['test_samples']))
    for model, c, v, r in grid:
        if model == 'gtca' and c == v:
            for m in ('Full', 'A5'):
                add(singles, m, v, r)
        elif model in BASELINES and c in ('mixed', v):
            add(mixed if c == 'mixed' else singles, model, v, r)
        else:
            raise ValueError((model, c, v))
    keys = list(product(GROUPS, people, speeds, range(5)))
    if set(keys) != singles.keys() or singles.keys() != mixed.keys():
        raise ValueError('Missing or extra paired records')
    values = {}
    for m in GROUPS:
        values[m] = tuple(np.array([[[rows[m,s,v,k] for k in range(5)] for v in speeds]
                                   for s in people]).mean(axis=2) for rows in (singles, mixed))
        x, y = values[m]
        np.testing.assert_allclose(y[:,:,0]/x[:,:,0], y[:,:,1]/x[:,:,1], rtol=1e-8)
    return people, values


def analyse(name, people, values):
    """All inference units are subjects. Differences follow the report's sign convention."""
    n = len(people)
    speeds = SPEEDS[name]
    draws = np.random.default_rng(20261221).integers(n, size=(10000, n))
    tests, individual = [], []

    def contrast(family, model, endpoint, metric, ref, other, direction=1, pct=False):
        d = direction*(other-ref)
        estimate = d.mean()
        boot = d[draws].mean(axis=1)
        if pct:
            estimate = 100*(other.mean()/ref.mean()-1)
            boot = 100*(other[draws].mean(axis=1)/ref[draws].mean(axis=1)-1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        tests.append(dict(dataset=name, family=family, model=model, endpoint=endpoint,
                          metric=metric, n=n, reference=ref.mean(), other=other.mean(),
                          difference=estimate, lo=lo, hi=hi, positive=int((d>0).sum()),
                          zero=int((d==0).sum()), p=signed_rank(d)))

    for j, metric in enumerate(METRICS):
        sign = -1 if metric == 'r2' else 1
        for i, v in enumerate((*speeds, 'overall')):
            def column(a):
                return a[:,:,j].mean(1) if v == 'overall' else a[:,i,j]
            for m in BASELINES:
                single, mixed = [column(a) for a in values[m]]
                contrast('structure', m, v, metric, column(values['A5'][1]), mixed, sign)
                if v != 'overall':
                    contrast('within', m, v, metric, single, mixed, pct=(j < 2))

    balance, means = {}, []
    for m, (single, mixed) in values.items():
        pct = 100*(mixed[:,:,0]/single[:,:,0]-1)
        if m in BASELINES:
            for i in range(1, len(speeds)):
                contrast('slow', m, speeds[i], 'rmse', pct[:,i], pct[:,0])
        measures = np.column_stack([pct.max(1), pct.mean(1), np.ptp(pct, axis=1)])
        balance[m] = measures
        for s, changes, row in zip(people, pct, measures, strict=True):
            individual.append(dict(dataset=name, subject=s, model=m,
                                   **dict(zip(speeds, changes)), **dict(zip(BALANCE, row))))
        ratio = 100*(mixed[:,:,0].mean(0)/single[:,:,0].mean(0)-1)
        summary = dict(dataset=name, model=m, n=n, group_pct=dict(zip(speeds, ratio)),
                       group_max=ratio.max(), group_range=np.ptp(ratio))
        for i, key in enumerate(BALANCE):
            x = measures[:,i]
            low, high = np.percentile(x[draws].mean(1), [2.5,97.5])
            summary[key] = (x.mean(), low, high)
        summary['slow_max'] = int((pct[:,0] == measures[:,0]).sum())
        means.append(summary)
    for m in GROUPS[1:]:
        for j, label in enumerate(BALANCE):
            contrast('balance', m, label, 'rmse', balance['Full'][:,j], balance[m][:,j])
    return tests, individual, means


def results(run):
    tests, individual, means = [], [], []
    for name in SPEEDS:
        a, b, c = analyse(name, *matrices(name, run))
        tests.extend(a)
        individual.extend(b)
        means.extend(c)
    families = defaultdict(list)
    for row in tests:
        f, m = row['family'], row['model']
        key = (f, row['metric'], row['endpoint']=='overall', f=='balance' and m=='A5')
        families[key].append(row)
    expected = sorted([6,15,15]*3 + [9,6,18])
    if sorted(map(len, families.values())) != expected or len(individual) != 170:
        raise ValueError('Unexpected test families')
    for family in families.values():
        for r, adj in zip(family, holm([r['p'] for r in family]), strict=True):
            r['holm'] = float(adj)
    return tests, individual, means
