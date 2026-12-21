"""Frozen-window metrics and directional subject-paired inference."""
from itertools import product

import numpy as np
from scipy.stats import rankdata

from .data import SPEEDS
from .evaluation import BINS, holm, speed_bin, write_csv
from .low_speed_analysis import ABS_J, REL, REL_J, WINDOWS, metrics, motion_states
from .speed_conditioned import SPEED_LABELS


def score(subject, model, condition, seed, trials, predictions, thresholds, include_trial_labels=False):
    speeds = tuple(predictions)
    y = np.concatenate([trials[s]['y'] for s in speeds])
    time = np.concatenate([trials[s]['time'] for s in speeds])
    scope = np.repeat(speeds, [len(trials[s]['y']) for s in speeds])
    pred = np.concatenate([predictions[s] for s in speeds])
    bins = speed_bin(y, thresholds)
    states = {}
    for radius in WINDOWS:
        local = [motion_states(trials[s]['time'], trials[s]['y'], bins[scope == s], radius)[0]
                 for s in speeds]
        states[radius] = {name: np.concatenate([item[name] for item in local])
                          for name in ('straight_low', 'sustained_low')}
    base = dict(subject=subject, model=model, condition=condition, seed=seed)
    rows = []
    for name in (*speeds, 'pooled'):
        selected = scope == name if name != 'pooled' else np.ones(len(y), dtype=bool)
        groups = {'all': selected, **{b: selected & (bins == i) for i, b in enumerate(BINS)}}
        for group, mask in groups.items():
            rows.append(dict(**base, scope=name, group=group, radius=0.,
                             **metrics(y, pred, time, scope, mask, group == BINS[0])))
        if name == 'pooled' and condition == 'mixed':
            for radius, masks in states.items():
                for group, mask in masks.items():
                    rows.append(dict(**base, scope=name, group=group, radius=radius,
                                     **metrics(y, pred, time, scope, mask)))
    if condition == 'mixed':
        rmse = float(np.mean([r['rmse'] for r in rows if r['scope'] in speeds and r['group'] == 'all']))
        template = next(r for r in rows if r['scope'] == 'pooled' and r['group'] == 'all')
        equal = {key: None for key in template}
        rows.append({**equal, **base, 'scope': 'equal_trial', 'group': 'all', 'radius': 0., 'rmse': rmse})
    point_rows = []
    for speed in speeds:
        one_hot = [int(value) for value in SPEED_LABELS[speed]] if model == 'SC' else [None]*3
        labels = dict(zip((f'condition_{s}' for s in SPEEDS), one_hot)) if include_trial_labels else {}
        for i, j in enumerate(np.flatnonzero(scope == speed)):
            point_rows.append(dict(**base, test_speed=speed, trial=trials[speed]['trial'],
                                   cycle=trials[speed]['cycle'][i], window_index=i,
                                   time_seconds=time[j], actual_rad_s=y[j], predicted_rad_s=pred[j],
                                   speed_bin=BINS[bins[j]],
                                   straight_low=bool(states[.2]['straight_low'][j]),
                                   sustained_low=bool(states[.2]['sustained_low'][j]), **labels))
    return rows, point_rows


KEYS = ('subject', 'model', 'condition', 'scope', 'group', 'radius')
COUNTS = ('sample_count', 'adjacent_pair_count', 'fragments', 'observed_duration_s')


def seed_means(rows, seeds):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in KEYS)
        group = groups.setdefault(key, {})
        if row['seed'] in group:
            raise ValueError(f'Duplicate seed in {key}')
        group[row['seed']] = row
    result = {}
    for key, by_seed in groups.items():
        if set(by_seed) != set(seeds):
            raise ValueError(f'Incomplete seeds in {key}')
        entries = list(by_seed.values())
        row = dict(zip(KEYS, key), seed_count=len(seeds))
        for field in entries[0]:
            if field in KEYS or field == 'seed':
                continue
            values = [r[field] for r in entries]
            if field in COUNTS:
                if any(v != values[0] for v in values):
                    raise ValueError(f'Metric coverage differs by seed: {key}/{field}')
                row[field] = values[0]
            else:
                row[field] = float(np.mean(values)) if all(v is not None for v in values) else None
        result[key] = row
    return result


def contrasts(candidate='Raw'):
    """Each contrast is written so its prespecified alternative is positive."""
    def term(model, condition='mixed', scope='pooled', group='all', sign=1, radius=0.):
        return model, condition, scope, group, radius, sign

    def rmse_loss(model, speed, sign=1):
        return term(model, scope=speed, sign=sign), term(model, speed, speed, sign=-sign)

    def gap(model, sign=1):
        return term(model, group='low', sign=sign), term(model, group='high', sign=-sign)

    def slow_gap(model, group, sign=1):
        return (term(model, scope='slow', group=group, sign=sign),
                term(model, 'slow', 'slow', group, -sign))

    if candidate == 'SC':
        def improvement(scope='pooled', group='all', sign=1):
            return term('TD', scope=scope, group=group, sign=sign), term('SC', scope=scope, group=group, sign=-sign)

        yield 'SC_primary', 'slow_mixed_rmse_improvement', 'rmse', improvement('slow'), False
        for q in REL:
            yield 'SC_primary', 'low_speed_improvement', q, improvement(group='low'), False
        for speed in SPEEDS[1:]:
            yield 'SC_h1_selectivity', f'reduction_in_slow_minus_{speed}_loss', 'rmse', (
                *improvement('slow'), *improvement(speed, sign=-1)), False
        for q in REL:
            yield 'SC_h2_gap', 'reduction_in_low_high_gap', q, (*gap('TD'), *gap('SC', -1)), False
        return

    for model, family in [(candidate, 'F1'), ('TD', 'TD_original')]:
        yield family, f'{model}_slow_mixed_loss', 'rmse', rmse_loss(model, 'slow'), False
        for q in REL:
            yield family, f'{model}_low_minus_high', q, gap(model), False
    yield 'F2', 'reduction_in_slow_mixed_loss', 'rmse', (*rmse_loss('TD', 'slow'),
                                                         *rmse_loss(candidate, 'slow', -1)), False
    for q in REL:
        yield 'F2', 'low_speed_improvement', q, (term('TD', group='low'),
                                                term(candidate, group='low', sign=-1)), False
        yield 'F5', 'reduction_in_low_high_gap', q, (*gap('TD'), *gap(candidate, -1)), False
    for speed in SPEEDS[1:]:
        yield 'F3', f'{candidate}_slow_minus_{speed}_loss', 'rmse', (*rmse_loss(candidate, 'slow'),
                                                                   *rmse_loss(candidate, speed, -1)), False
        yield 'F4', f'reduction_in_slow_minus_{speed}_loss', 'rmse', (
            *rmse_loss('TD', 'slow'), *rmse_loss('TD', speed, -1),
            *rmse_loss(candidate, 'slow', -1), *rmse_loss(candidate, speed)), False
    for speed in SPEEDS:
        yield 'F6', f'{speed}_mixed_improvement', 'rmse', (term('TD', scope=speed),
                                                          term(candidate, scope=speed, sign=-1)), False
    for model in ('TD', candidate):
        for q in REL:
            yield f'A1_{model}', 'straight_low_minus_high', q, (
                term(model, group='straight_low', radius=.2), term(model, group='high', sign=-1)), True
        for q in ('rmse', REL_J):
            yield f'B_{model}', 'B1_slow_low_loss', q, slow_gap(model, 'low'), True
            yield f'B_{model}', 'B2_slow_low_minus_medium_loss', q, (
                *slow_gap(model, 'low'), *slow_gap(model, 'medium', -1)), True
    for q in REL:
        yield 'A1_input', 'straight_low_improvement', q, (
            term('TD', group='straight_low', radius=.2),
            term(candidate, group='straight_low', radius=.2, sign=-1)), True
    for q in ('rmse', REL_J):
        low = (*slow_gap('TD', 'low'), *slow_gap(candidate, 'low', -1))
        yield 'B_input', 'B1_reduction_in_slow_low_loss', q, low, True
        yield 'B_input', 'B2_reduction_in_slow_low_minus_medium_loss', q, (
            *low, *slow_gap('TD', 'medium', -1), *slow_gap(candidate, 'medium')), True


def wilcoxon_greater(differences):
    nonzero = differences[differences != 0]
    if not len(nonzero):
        return 0., 1.
    ranks = np.rint(2*rankdata(np.abs(nonzero), method='average')).astype(int)
    observed = ranks[nonzero > 0].sum()
    signs = np.asarray(list(product((0, 1), repeat=len(ranks))))
    return observed/2, float(np.mean(signs @ ranks >= observed))


def bootstrap_interval(delta, spec):
    rng = np.random.default_rng(spec['seed'])
    return np.quantile(rng.choice(delta, (spec['bootstrap_resamples'], len(delta))).mean(axis=1), [.025, .975])


def paired_statistics(subjects, means, spec, candidate='Raw'):
    rows, differences = [], []
    for family, name, metric, terms, supplementary in contrasts(candidate):
        paired = []
        for subject in subjects:
            values = []
            for model, condition, scope, group, radius, sign in terms:
                row = means[(subject, model, condition, scope, group, radius)]
                value = row[metric]
                if value is None or (supplementary and (row['sample_count'] < 20
                        or (metric in (ABS_J, REL_J) and row['adjacent_pair_count'] < 10))):
                    break
                values.append(sign*value)
            if len(values) == len(terms):
                paired.append(sum(values))
                differences.append(dict(family=family, contrast=name, metric=metric,
                                        subject=subject, difference=paired[-1]))
        delta = np.asarray(paired)
        n = len(delta)
        minimum = spec['minimum_supplementary_pairs'] if supplementary else 1
        w, p = wilcoxon_greater(delta) if n >= minimum else (None, None)
        ci = bootstrap_interval(delta, spec) if n >= minimum else (None, None)
        sd = delta.std(ddof=1) if n > 1 else 0.
        rows.append(dict(family=family, contrast=name, metric=metric, alternative='greater',
                         n_pairs=n, n_positive=int((delta > 0).sum()), n_zero=int((delta == 0).sum()),
                         mean_difference=float(delta.mean()) if n else None,
                         ci95_low=ci[0], ci95_high=ci[1], dz=float(delta.mean()/sd) if sd > 0 else None,
                         w_plus=w, p_raw=p, p_holm=None, significant=None))
    for family in dict.fromkeys(r['family'] for r in rows):
        members = [r for r in rows if r['family'] == family]
        for row, adjusted in zip(members, holm([r['p_raw'] if r['p_raw'] is not None else 1. for r in members])):
            if row['p_raw'] is not None:
                significant = (adjusted < spec['alpha'] and row['mean_difference'] > 0 if candidate == 'SC'
                               else adjusted <= spec['alpha'])
                row.update(p_holm=adjusted, significant=significant)
    return rows, differences


def save_evaluation(run, subjects, rows, seeds, spec, candidate='Raw'):
    means = seed_means(rows, seeds)
    write_csv(run/'subject_metrics.csv', rows)
    write_csv(run/'subject_seed_means.csv', list(means.values()))
    statistics, differences = paired_statistics(subjects, means, spec, candidate)
    write_csv(run/'paired_statistics.csv', statistics)
    write_csv(run/'paired_differences.csv', differences)
    h1, h2 = [], []
    for subject in subjects:
        for speed in SPEEDS:
            def rmse(model, condition):
                return means[(subject, model, condition, speed, 'all', 0.)]['rmse']
            row = dict(subject=subject, test_speed=speed)
            for model in ('TD', candidate):
                single, mixed = rmse('TD' if candidate == 'SC' else model, speed), rmse(model, 'mixed')
                single_key = 'SC_TD_single_reference_rmse' if model == 'SC' else f'{model}_single_rmse'
                row.update({single_key: single, f'{model}_mixed_rmse': mixed,
                            f'{model}_mixed_loss': mixed-single,
                            f'{model}_relative_increase': (mixed-single)/single if single else None})
            h1.append(dict(**row, mixed_loss_reduction=row['TD_mixed_loss']-row[f'{candidate}_mixed_loss']))
        for group in BINS:
            td, new = (means[(subject, m, 'mixed', 'pooled', group, 0.)] for m in ('TD', candidate))
            row = dict(subject=subject, speed_bin=group, target_rms=td['target_rms'],
                       sample_count=td['sample_count'], adjacent_pair_count=td['adjacent_pair_count'])
            for metric in ('rmse', 'nrmse', ABS_J, REL_J):
                a, b = td[metric], new[metric]
                row.update({f'TD_{metric}': a, f'{candidate}_{metric}': b,
                            f'improvement_{metric}': a-b if a is not None and b is not None else None})
            h2.append(row)
    write_csv(run/'h1_losses.csv', h1)
    write_csv(run/'h2_metrics.csv', h2)
    title = {'Raw': '原始肌电输入对照', 'TD6': 'CNN-LSTM 六特征输入对照',
             'SC': 'CNN-LSTM 试次速度条件化验证'}[candidate]
    report = [f'# ULTra {title}', '',
              f'TD 使用已归档的 CNN-LSTM 测试预测，{candidate} 使用本次运行生成的测试预测。',
              f'受试者 {len(subjects)} 人。每人先平均 {len(seeds)} 个种子的指标，再形成配对差。',
              '使用精确单侧 Wilcoxon 符号秩检验，备择为配对差大于零，按检验族执行 Holm 校正。', '',
              '| 检验族 | 对照 | 指标 | 配对数 | 平均差 | 95% CI | Holm p |',
              '|---|---|---|---:|---:|---:|---:|']
    def fmt(value):
        return 'NA' if value is None else f'{value:.4g}'
    for r in statistics:
        report.append(f"| {r['family']} | {r['contrast']} | {r['metric']} | {r['n_pairs']} | "
                      f"{fmt(r['mean_difference'])} | [{fmt(r['ci95_low'])}, {fmt(r['ci95_high'])}] | "
                      f"{fmt(r['p_holm'])} |")
    if candidate == 'SC':
        report.extend(['', 'SC 使用真实试次速度条件。两种 Mixed 模型的 H1 损失均相对于历史 TD 单速模型。',
                       'SC_primary 检验 Slow RMSE 与瞬时低速两项相对指标。中高速及附加状态比较报告配对差与区间。'])
        write_sc_descriptives(run, subjects, means, spec)
    else:
        report.extend(['', f'F1 检查 {candidate} 是否复现 H1/H2，F2 检验更换输入后的低速改善，F6 给出各试次实际精度变化。',
                       '结合各配对区间和逐人分布判断中高速性能，当前协议未设非劣效界值。'])
    (run/'report.md').write_text('\n'.join(report)+'\n', encoding='utf-8')
    return h1, h2, differences


def write_sc_descriptives(run, subjects, means, spec):
    def term(model, scope, group, sign, condition='mixed', radius=0.):
        return model, condition, scope, group, radius, sign

    def improvement(scope, group, radius=0.):
        return term('TD', scope, group, 1, radius=radius), term('SC', scope, group, -1, radius=radius)

    def slow_loss(model, group, sign=1):
        return term(model, 'slow', group, sign), term('TD', 'slow', group, -sign, condition='slow')

    four = ('rmse', 'nrmse', ABS_J, REL_J)
    definitions = [(scope, four, improvement(scope, 'all'), False) for scope in (*SPEEDS, 'pooled')]
    definitions.append(('equal_trial', ('rmse',), improvement('equal_trial', 'all'), False))
    definitions.extend((f'instantaneous_{group}', four, improvement('pooled', group), False)
                       for group in ('low', 'medium', 'high'))
    definitions.append(('A1_straight_low_improvement', REL, improvement('pooled', 'straight_low', .2), True))
    for model in ('TD', 'SC'):
        definitions.extend([
            (f'A1_{model}_straight_low_minus_high', REL, (term(model, 'pooled', 'straight_low', 1, radius=.2),
                                                          term(model, 'pooled', 'high', -1)), True),
            (f'B1_{model}_slow_low_loss', ('rmse', REL_J), slow_loss(model, 'low'), True),
            (f'B2_{model}_slow_low_minus_medium_loss', ('rmse', REL_J),
             (*slow_loss(model, 'low'), *slow_loss(model, 'medium', -1)), True),
        ])
    for group in ('low', 'medium'):
        definitions.append((f'Slow_instantaneous_{group}_improvement', ('rmse', REL_J),
                            improvement('slow', group), True))
    rows, individual = [], []
    for name, metrics, terms, gated in definitions:
        for metric in metrics:
            differences = []
            for subject in subjects:
                selected = [(means[subject, *key], sign) for *key, sign in terms]
                if any(row[metric] is None for row, _ in selected):
                    continue
                if gated and any(row['sample_count'] < 20 or (metric in (ABS_J, REL_J)
                                 and row['adjacent_pair_count'] < 10) for row, _ in selected):
                    continue
                delta = sum(row[metric]*sign for row, sign in selected)
                differences.append(delta)
                individual.append(dict(comparison=name, metric=metric, subject=subject, difference=delta))
            low, high = bootstrap_interval(differences, spec) if differences else (None, None)
            rows.append(dict(comparison=name, metric=metric, n_pairs=len(differences),
                             mean_difference=float(np.mean(differences)) if differences else None,
                             ci95_low=low, ci95_high=high))
    write_csv(run/'descriptive_comparisons.csv', rows)
    write_csv(run/'descriptive_subject_differences.csv', individual)
