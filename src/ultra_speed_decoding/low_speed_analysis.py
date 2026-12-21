"""Two post-hoc tests of instantaneous low-speed velocity decoding."""
from collections import defaultdict
import csv
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import wilcoxon

from src.preprocessing.emg import sha256
from .data import ROOT, SPEEDS, load_features, read_json, verify_dataset, write_json
from .evaluation import BINS, error_metrics, holm, speed_bin
from .training import new_run

BASE = ROOT/'outputs/ULTra-MoCap/speed_decoding/experiments/training_speed'
REPORT = ROOT/'docs/report/ULTra低速角速度解码补充验证报告.md'
STUDIES = dict(zip(
    ('ols', 'ridge', 'mlp', 'cnn_deep', 'cnn_lstm'),
    ('study_ols_rad_s_20261212_105455', 'study_ridge_rad_s_20261211_235245',
     'study_rad_s_20261211_220754', 'study_cnn_deep_rad_s_20261212_130614',
     'study_cnn_lstm_rad_s_20261211_235941'),
))
WINDOWS = (.2, .1, .3)
GATES = ((20, 10), (10, 5), (40, 20))
SEED = 20261211
NAMES = ('target_rms', 'rmse', 'nrmse', 'error_difference_rms',
         'relative_error_difference_rms', 'wrong_direction', 'zero_output')
ABS_J, REL_J = NAMES[3:5]
REL = ('nrmse', REL_J)
ERRORS = ('rmse', 'nrmse', ABS_J, REL_J, 'wrong_direction')
SCOPES = ('pooled', *SPEEDS)


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def motion_states(time, y, bins, radius):
    # Fix ambiguous boundaries before inspecting prediction errors. A long
    # near-stationary run and both edges of each contiguous recording block
    # are censored with the same radius used for assigning turns.
    connected = np.isclose(np.diff(time), .02, atol=1e-8, rtol=0)
    blocks = np.cumsum(np.r_[0, ~connected])
    active = np.flatnonzero(bins != 0)
    left, right = active[:-1], active[1:]
    turns = (blocks[left] == blocks[right]) & (time[right]-time[left] <= .6+1e-8)
    turns &= np.sign(y[left]) != np.sign(y[right])
    pivots = (time[left[turns]]+time[right[turns]])/2
    near = np.any(np.abs(time[:, None]-pivots) <= radius+1e-8, axis=1)
    uncertain = np.zeros(len(time), dtype=bool)
    for block in np.split(np.arange(len(time)), np.flatnonzero(~connected)+1):
        t = time[block]
        uncertain[block] |= (t <= t[0]+radius+1e-8) | (t >= t[-1]-radius-1e-8)
    stationary = np.flatnonzero(bins == 0)
    for part in np.split(stationary, np.flatnonzero((np.diff(stationary) != 1)
                         | (np.diff(blocks[stationary]) != 0))+1):
        if len(part) and time[part[-1]]-time[part[0]] > .6+1e-8:
            uncertain |= (blocks == blocks[part[0]]) & (time >= time[part[0]]-radius-1e-8) & (time <= time[part[-1]]+radius+1e-8)
    low = bins == 1
    straight = low & ~near & ~uncertain
    straight_indices = np.flatnonzero(straight)
    runs = np.split(straight_indices, np.flatnonzero(
        (np.diff(straight_indices) != 1) | (np.diff(blocks[straight]) != 0))+1)
    sustained = np.zeros(len(time), dtype=bool)
    for run in runs:
        if len(run) >= 11 and time[run[-1]]-time[run[0]] >= .2-1e-8:
            sustained[run] = True
    masks = dict(near_stationary=bins == 0, low=low, medium=bins == 2, high=bins == 3,
                 turn_low=low & near & ~uncertain, straight_low=straight, sustained_low=sustained,
                 uncertain_low=low & uncertain, high_away=(bins == 3) & ~near & ~uncertain)
    return masks, pivots, uncertain


def pair_mask(time, trial, mask):
    return (mask[:-1] & mask[1:] & (trial[:-1] == trial[1:])
            & np.isclose(np.diff(time), .02, rtol=0, atol=1e-8))


def metrics(y, pred, time, trial, mask, stationary=False):
    result = error_metrics(y, pred, time, trial, mask, not stationary)
    count = result['sample_count']
    result.update(
        fragments=count-result['adjacent_pair_count'],
        observed_duration_s=.02*result['adjacent_pair_count'],
        wrong_direction=float(np.mean((y[mask]*pred[mask]) < 0)) if count and not stationary else None,
        zero_output=float(np.mean(pred[mask] == 0)) if count else None,
    )
    return result


def matched_metrics(y, pred, time, trial, masks, edges):
    """Equalize trial/bin composition separately for windows and intact pairs."""
    error = pred-y
    pairs = [pair_mask(time, trial, mask) for mask in masks]
    window_bin = np.digitize(abs(y), edges, right=True)
    pair_bin = np.digitize((abs(y[:-1])+abs(y[1:]))/2, edges, right=True)
    total = np.zeros(2, dtype=int)
    sums = np.zeros((2, 6))
    for speed in SPEEDS:
        for bin_id in range(3):
            win = [mask & (trial == speed) & (window_bin == bin_id) for mask in masks]
            pp = [mask & (trial[:-1] == speed) & (pair_bin == bin_id) for mask in pairs]
            nw, npair = min(x.sum() for x in win), min(x.sum() for x in pp)
            total += [nw, npair]
            for i, (w, p) in enumerate(zip(win, pp)):
                if nw:
                    sums[i, :4] += nw*np.array([np.mean(y[w]**2), np.mean(error[w]**2),
                                                 np.mean(y[w]*pred[w] < 0), np.mean(pred[w] == 0)])
                if npair:
                    sums[i, 4:6] += npair*np.array([np.mean(np.diff(error)[p]**2),
                                                    np.mean(((y[:-1]**2+y[1:]**2)/2)[p])])
    nw, npair = map(int, total)
    for values, mask, p in zip(sums, masks, pairs):
        a, rms = np.sqrt(values[:2]/nw) if nw else (np.nan, np.nan)
        je, pair_a = np.sqrt(values[4:6]/npair) if npair else (np.nan, np.nan)
        yield dict(zip(NAMES, (a, rms, rms/a, je, je/pair_a,
                               values[2]/nw if nw else None, values[3]/nw if nw else None)),
                   sample_count=nw, adjacent_pair_count=npair, matched_pair_rms=pair_a,
                   window_coverage=nw/mask.sum() if mask.any() else None,
                   pair_coverage=npair/p.sum() if p.any() else None)


def frozen_inputs():
    batches = {model: read_json(BASE/run/'manifest.json') for model, run in STUDIES.items()}
    reference = batches['mlp']
    manifest_path = Path(reference['dataset_manifest'])
    data = verify_dataset(manifest_path)
    token = sha256(manifest_path)
    if any(r['status'] != 'evaluated' or r['dataset_manifest_sha256'] != token or
           r['dataset_fingerprint'] != data['fingerprint'] for r in batches.values()):
        raise ValueError('Expected five evaluated studies sharing a frozen dataset')
    inputs = []
    subjects = reference['spec']['subjects']
    recon = {metric: 0. for metric in ('rmse', 'nrmse', ABS_J)}
    for subject in subjects:
        segments = {v: load_features(manifest_path, data, subject, v, 'test') for v in SPEEDS}
        time = np.concatenate([segments[v]['time'] for v in SPEEDS])
        y = np.concatenate([segments[v]['y'] for v in SPEEDS])
        trial = np.repeat(SPEEDS, [len(segments[v]['y']) for v in SPEEDS])
        thresholds = data['speed_bins'][subject]
        bins = speed_bin(y, thresholds)
        train = np.concatenate([load_features(manifest_path, data, subject, v, 'train')['y'] for v in SPEEDS])
        edges = np.quantile(abs(train)[speed_bin(train, thresholds) == 1], [1/3, 2/3])
        predictions = {}
        for model, batch in batches.items():
            for condition in ('mixed', 'mixed_matched_slow', *SPEEDS):
                job = batch['jobs'][f'{subject}/{condition}']
                run = Path(job['run'])
                meta = read_json(run/'manifest.json')
                path = run/'test_predictions.csv'
                expected = meta['evaluation_files']['test_predictions.csv']
                if sha256(path) != expected:
                    raise ValueError(f'Prediction checksum differs: {path}')
                original = {(int(r['seed']), r['test_speed'], r['speed_bin']): r
                            for r in csv_rows(run/'test_metrics.csv')}
                by_seed = defaultdict(list)
                for row in csv_rows(path):
                    if row['subject'] != subject or row['condition'] != condition:
                        raise ValueError(f'Prediction inventory differs: {path}')
                    by_seed[int(row['seed'])].append(row)
                if set(by_seed) != set(range(5)):
                    raise ValueError(f'Prediction seeds differ: {path}')
                for seed, entry in sorted(by_seed.items()):
                    def column(key, dtype):
                        return np.asarray([r[key] for r in entry], dtype=dtype)
                    if (not np.array_equal(column('test_speed', str), trial)
                            or not np.allclose(column('time_seconds', float), time, rtol=0, atol=1e-9)
                            or not np.allclose(column('actual_rad_s', float), y, rtol=0, atol=1e-9)
                            or not np.array_equal(column('speed_bin', str), np.asarray(BINS)[bins])):
                        raise ValueError(f'Prediction windows differ: {path}, seed {seed}')
                    pred = column('predicted_rad_s', float)
                    if not np.isfinite(pred).all():
                        raise ValueError(f'Nonfinite prediction: {path}')
                    predictions[model, condition, int(seed)] = pred
                    checks = [(v, 'all', trial == v) for v in SPEEDS]
                    checks += [('pooled', BINS[b], bins == b) for b in (1, 3)]
                    for v, b, mask in checks:
                        m = metrics(y, pred, time, trial, mask)
                        for key in recon:
                            previous = original[(seed, v, b)][key]
                            if m[key] is None and not previous:
                                continue
                            change = abs(m[key]-float(previous))
                            if change > 1e-9:
                                raise ValueError(f'Saved metric mismatch: {path}, seed {seed}, {v}/{b}/{key}')
                            recon[key] = max(recon[key], change)
                inputs.append(dict(subject=subject, model=model, condition=condition,
                                   predictions=str(path.relative_to(ROOT)), sha256=expected))
        yield subject, y, time, trial, bins, edges, predictions, inputs, recon


def collect():
    rows, coverage, annotations = [], [], []
    for subject, y, time, trial, bins, edges, predictions, inputs, recon in frozen_inputs():
        print(f'Verified stored predictions and aligned states for {subject}', flush=True)
        for radius in WINDOWS:
            states, turn_count, uncertain, turns = defaultdict(list), {}, {}, {}
            for speed in SPEEDS:
                at = trial == speed
                masks, pivots, unknown = motion_states(time[at], y[at], bins[at], radius)
                turn_count[speed], turns[speed], uncertain[speed] = len(pivots), pivots.tolist(), unknown
                for k, mask in masks.items():
                    states[k].append(mask)
            states = {k: np.concatenate(v) for k, v in states.items()}
            uncertain_all = np.concatenate([uncertain[v] for v in SPEEDS])
            for i in range(len(y)):
                annotations.append(dict(subject=subject, trial=trial[i], timestamp=time[i], y_true=y[i],
                                        radius=radius, bin=BINS[bins[i]],
                                        uncertain=bool(uncertain_all[i]),
                                        **{k: bool(v[i]) for k, v in states.items()}))
            for scope in SCOPES:
                selected = (trial == scope) if scope != 'pooled' else np.ones(len(y), dtype=bool)
                for group, mask in states.items():
                    m = metrics(y, y, time, trial, mask & selected)
                    coverage.append(dict(subject=subject, trial=scope, radius=radius, state=group,
                                         turns=turn_count.get(scope, sum(turn_count.values())),
                                         turn_times=turns.get(scope), target_rms=m['target_rms'],
                                         uncertain_windows=sum(u.sum() for s, u in uncertain.items()
                                                               if scope in ('pooled', s)),
                                         match_speed_edge1=edges[0], match_speed_edge2=edges[1],
                                         **{k: m[k] for k in ('sample_count', 'adjacent_pair_count',
                                                                'fragments', 'observed_duration_s')}))
                for (model, condition, seed), pred in predictions.items():
                    is_a = condition == 'mixed'
                    is_b = radius == .2 and scope in SPEEDS and condition in (
                        'mixed', scope, *(['mixed_matched_slow'] if scope == 'slow' else []))
                    if not (is_a or is_b):
                        continue
                    base = dict(subject=subject, model=model, condition=condition, seed=seed, radius=radius, scope=scope)
                    for group, mask in states.items():
                        rows.append(dict(**base, group=group, **metrics(y, pred, time, trial, mask & selected,
                                                                        group == 'near_stationary')))
                    if radius == .2 and scope == 'pooled' and is_a:
                        match = matched_metrics(y, pred, time, trial, (states['turn_low'], states['straight_low']), edges)
                        for group, m in zip(('match_turn', 'match_straight'), match):
                            rows.append(dict(**base, group=group, **m))
    return rows, coverage, annotations, inputs, recon


def comparisons():
    """Declare the contrast and correction families independently of data."""
    def term(group, condition='mixed', scope='pooled', sign=1):
        return scope, condition, group, sign

    def item(name, family, metrics, *terms, radius=.2, gate=(20, 10)):
        return name, family, metrics, terms, radius, gate

    a = (
        ('A1', 'A_main', 'straight_low', 'high'),
        ('A2', 'A_secondary', 'turn_low', 'straight_low'),
        ('A3', 'A_secondary', 'sustained_low', 'high'),
    )
    for name, family, lo, hi in a:
        yield item(name, family, REL, term(lo), term(hi, sign=-1))
        yield item(name, 'A_other', ('rmse', ABS_J, 'wrong_direction'), term(lo), term(hi, sign=-1))
        for r in WINDOWS[1:]:
            yield item(name, f'A_radius_{r}', REL, term(lo), term(hi, sign=-1), radius=r)
        for g in GATES[1:]:
            yield item(name, f'A_gate_{g[0]}', REL, term(lo), term(hi, sign=-1), gate=g)
        if name != 'A2':
            yield item(name+'_away', 'A_clean_high', REL, term(lo), term('high_away', sign=-1))
            for scope in SPEEDS:
                yield item(name+'_'+scope, 'A_trial_'+scope, REL,
                           term(lo, scope=scope), term(hi, scope=scope, sign=-1))
    yield item('A2_matched', 'A_match', ERRORS, term('match_turn'), term('match_straight', sign=-1))

    def gap(group, scope='slow', condition='mixed', sign=1):
        return term(group, condition, scope, sign), term(group, scope, scope, -sign)

    b_main = (
        ('B1', gap('low')),
        ('B2', (*gap('low'), *gap('medium', sign=-1))),
    )
    main_metrics = ('rmse', REL_J)
    for name, terms in b_main:
        yield item(name, 'B_main', main_metrics, *terms)
        yield item(name, 'B_other', ('nrmse', ABS_J, 'wrong_direction'), *terms)
        for g in GATES[1:]:
            yield item(name, f'B_gate_{g[0]}', main_metrics, *terms, gate=g)
    for group in ('low', 'medium'):
        terms = gap(group, condition='mixed_matched_slow')
        yield item('B3_'+group, 'B3', main_metrics, *terms)
        yield item('B3_'+group, 'B_other', ('nrmse', ABS_J, 'wrong_direction'), *terms)
    for c in ('slow', 'mixed'):
        yield item('B4_'+c, 'B4', REL, term('low', c, 'slow'), term('medium', c, 'slow', -1))
    for group in ('turn_low', 'straight_low', 'sustained_low'):
        yield item('B1_'+group, 'B_state', ERRORS, *gap(group))
    for trial in SPEEDS[1:]:
        yield item('B1_'+trial, 'B_'+trial, ERRORS, *gap('low', trial))
        yield item('B2_'+trial, 'B_'+trial, ERRORS, *gap('low', trial), *gap('medium', trial, sign=-1))


def paired(per_seed):
    keys = ('subject', 'model', 'condition', 'radius', 'scope', 'group')
    grouped = defaultdict(list)
    for row in per_seed:
        grouped[tuple(row[k] for k in keys)].append(row)
    averages = []
    table = {}
    metric_names = (*NAMES, 'error_std', 'bias', 'sample_count', 'adjacent_pair_count', 'fragments',
                    'observed_duration_s', 'window_coverage', 'pair_coverage', 'matched_pair_rms')
    for key, group in grouped.items():
        if {r['seed'] for r in group} != set(range(5)) or len(group) != 5:
            raise ValueError(f'Incomplete seeds: {key}')
        values = {}
        for k in metric_names:
            col = np.asarray([r.get(k) for r in group], dtype=float)
            values[k] = float(col.mean()) if np.isfinite(col).all() else np.nan
        table[key] = values
        averages.append({**dict(zip(keys, key)), **values})
    subjects = sorted({r['subject'] for r in per_seed})
    rows, inputs = [], []
    rng = np.random.default_rng(SEED)
    for model in STUDIES:
        for name, family, names, terms, radius, gate in comparisons():
            for metric in names:
                used = []
                for subject in subjects:
                    values = [table[(subject, model, c, radius, s, g)] for s, c, g, _ in terms]
                    valid = all(np.isfinite(v[metric]) and v['sample_count'] >= gate[0]
                                and (metric not in (ABS_J, REL_J) or v['adjacent_pair_count'] >= gate[1])
                                for v in values)
                    if valid:
                        left = sum(v[metric] for v, term in zip(values, terms) if term[-1] == 1)
                        right = sum(v[metric] for v, term in zip(values, terms) if term[-1] == -1)
                        used.append((left, right))
                    else:
                        left = right = np.nan
                    inputs.append(dict(model=model, contrast=name, family=family, metric=metric, subject=subject,
                                       eligible=valid, left=left, right=right, difference=left-right,
                                       windows=';'.join(str(int(v['sample_count'])) for v in values),
                                       pairs=';'.join(str(int(v['adjacent_pair_count'])) for v in values)))
                n = len(used)
                left, right = np.array(used).T if n else (np.array([]), np.array([]))
                diff = left-right
                ci_lo = ci_hi = raw = dz = np.nan
                if n >= 8:
                    raw = 1. if np.all(diff == 0) else wilcoxon(diff, zero_method='wilcox',
                                                               alternative='two-sided').pvalue
                    lo, hi = np.quantile(rng.choice(diff, (10000, n), replace=True).mean(axis=1), [.025, .975])
                    ci_lo, ci_hi = float(lo), float(hi)
                    sd = np.std(diff, ddof=1)
                    if sd:
                        dz = np.mean(diff)/sd
                rows.append(dict(model=model, contrast=name, family=family, metric=metric, radius=radius,
                                 min_windows=gate[0], min_pairs=gate[1], n=n, positive=int(sum(diff > 0)),
                                 left=left.mean() if n else np.nan, right=right.mean() if n else np.nan,
                                 difference=diff.mean() if n else np.nan, ci_low=ci_lo, ci_high=ci_hi,
                                 dz=dz, p_raw=raw))
    families = defaultdict(list)
    for row in rows:
        families[row['model'], row['family']].append(row)
    for group in families.values():
        adjusted = holm([r['p_raw'] if np.isfinite(r['p_raw']) else 1 for r in group])
        for row, value in zip(group, adjusted):
            row['p_holm'] = value if np.isfinite(row['p_raw']) else np.nan
    return rows, inputs, averages


def save_rows(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ('' if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v)
                             for k, v in row.items()})


def analyze():
    per_seed, coverage, annotations, sources, reconstruction = collect()
    stats, inputs, averages = paired(per_seed)
    root = ROOT/'outputs/ULTra-MoCap/speed_decoding/experiments/low_speed_validation'
    run = new_run(root, 'angular_velocity')
    artifacts = {
        'window_states.csv': annotations, 'state_coverage.csv': coverage, 'source_predictions.csv': sources,
        'seed_metrics.csv': per_seed, 'subject_metrics.csv': averages,
        'paired_inputs.csv': inputs, 'paired_statistics.csv': stats,
    }
    for name, rows in artifacts.items():
        save_rows(run/name, rows)
    write_json(run/'manifest.json', {
        'status': 'complete', 'time': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'scope': 'post_hoc_angular_velocity', 'studies': STUDIES, 'seed': SEED, 'bootstrap_resamples': 10000,
        'radii_s': list(WINDOWS), 'minimum_windows_pairs': [list(g) for g in GATES], 'minimum_subjects': 8,
        'motion_rules': {'max_turn_bracket_s': .6, 'long_stationary_s': .6, 'min_sustained_s': .2,
                         'clock_step_s': .02, 'boundary_and_long_pause_margin': 'same as reversal radius'},
        'comparison_schedule': list(comparisons()), 'max_original_metric_discrepancy': reconstruction,
        'code_sha256': sha256(Path(__file__)),
        'artifacts': {name: sha256(run/name) for name in artifacts},
    })
    return run
