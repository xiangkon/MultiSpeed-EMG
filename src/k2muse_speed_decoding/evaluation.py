"""Paired K2MUSE Trial01 results from complete, cohort-wide training seeds."""

import csv
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from src.ultra_speed_decoding.evaluation import holm
from .data import SPEEDS


MODELS = ('gtca', 'cnn_lstm', 'cnn', 'mlp')
NAMES = ('GTCA-Net', 'CNN-LSTM', 'CNN', 'MLP')
CONDITIONS = (*SPEEDS, 'mixed')
METRICS = ('rmse', 'nrmse', 'r2', 'error_std', 'r')
LABELS = ('慢速', '常速', '快速')
BOOTSTRAP_SEED = 20261221
RESAMPLES = 10_000


def _read(run):
    """Require all 19 subjects, four models and four fits per seed before use."""
    manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8-sig'))
    people, seeds = manifest['subjects'], manifest['seeds']
    if (len(people) != 19 or len(set(people)) != 19 or 'P01' in people or 'P11' not in people
            or seeds != list(range(5)) or manifest['updates'] != 5000):
        raise ValueError('Unexpected Trial01 protocol or cohort')
    rows, tests = {}, Counter()
    path = run / 'metrics.csv'
    if path.exists():
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            required = {'subject', 'seed', 'condition', 'model', 'speed', *METRICS}
            if not required.issubset(reader.fieldnames or ()):
                raise ValueError('Incomplete metrics.csv header')
            for row in reader:
                key = (int(row['seed']), row['subject'], row['model'], row['condition'], row['speed'])
                seed, person, model, condition, speed = key
                if (seed not in seeds or person not in people or model not in MODELS
                        or condition not in CONDITIONS or speed not in SPEEDS or key in rows):
                    raise ValueError(f'Duplicate or unknown test record {key}')
                rows[key] = row
                tests[key[:-1]] += 1
    fits = Counter(key[0] for key, count in tests.items() if count == len(SPEEDS))
    per_seed = len(people) * len(MODELS) * len(CONDITIONS)
    complete = [seed for seed in seeds if fits[seed] == per_seed]
    means = None
    if complete:
        # Unfinished seeds contribute neither paired observations nor group means.
        ordered = [rows[key] for key in product(complete, people, MODELS, CONDITIONS, SPEEDS)]
        values = np.asarray([[float(row[m]) for m in METRICS] for row in ordered])
        if (not np.isfinite(values).all() or np.any(values[:, :2] <= 0)
                or np.any(values[:, 3] < 0)):
            raise ValueError('Invalid metrics in a complete seed')
        shape = (len(complete), len(people), len(MODELS), len(CONDITIONS), len(SPEEDS))
        values = values.reshape(*shape, len(METRICS))
        # Each person and speed must describe the same target across fits.
        rms = values[..., 0] / values[..., 1]
        if not np.allclose(rms, rms[:1, :, :1, :1], rtol=1e-7, atol=1e-10):
            raise ValueError('Inconsistent target RMS across models, conditions or seeds')
        if 'windows' in ordered[0]:
            count = np.asarray([int(row['windows']) for row in ordered]).reshape(shape)
            if (count <= 0).any() or not (count == count[:1, :, :1, :1]).all():
                raise ValueError('Inconsistent test windows across models, conditions or seeds')
        means = values.mean(axis=0)
    return people, complete, fits.total(), per_seed * len(seeds), means


def _signed_rank(delta):
    """Exact Wilcoxon tails via a subset-sum distribution of doubled midranks."""
    x = delta[delta != 0]
    ranks = np.rint(2 * rankdata(abs(x))).astype(int)
    observed = ranks[x > 0].sum()
    counts = np.zeros(ranks.sum() + 1, dtype=np.int64)
    counts[0] = 1
    for rank in ranks:
        counts[rank:] += counts[:-rank]
    upper = counts[observed:].sum() / counts.sum()
    lower = counts[:observed + 1].sum() / counts.sum()
    return upper, min(1., 2 * min(upper, lower))


def _sign_flip(delta):
    """Exact sign randomization of the paired mean for individual percentage changes."""
    distribution = np.zeros(1)
    for value in delta[delta != 0]:
        distribution = np.concatenate([distribution + value, distribution - value])
    observed = delta.sum()
    tol = np.finfo(float).eps * len(delta) * np.sum(abs(delta))
    return (np.mean(distribution >= observed - tol),
            np.mean(abs(distribution) >= abs(observed) - tol))


def _interval(x, draws, denominator=None):
    mean = x[draws].mean(axis=1)
    if denominator is not None:
        mean = 100 * (mean / denominator[draws].mean(axis=1) - 1)
    return np.quantile(mean, [.025, .975])


def _paired(endpoints, draws):
    """Positive differences favor GTCA-Net. Correct the two tails separately."""
    tests, families = {}, defaultdict(list)
    for (kind, speed, metric), group in endpoints.items():
        family = (kind, speed) if kind in ('single', 'mixed') else kind
        test = _sign_flip if kind == 'percent' else _signed_rank
        for model in range(1, len(MODELS)):
            delta = group[:, model] - group[:, 0]
            if metric == 'r2':
                delta = -delta
            one, two = test(delta)
            row = dict(mean=delta.mean(), ci=_interval(delta, draws),
                       positive=int((delta > 0).sum()), p=one, p_two=two)
            tests[kind, speed, metric, model] = row
            families[family].append(row)
    for rows in families.values():
        for field in ('p', 'p_two'):
            for row, adjusted in zip(rows, holm([r[field] for r in rows])):
                row[field + '_holm'] = adjusted
    return tests


class Analysis:
    """Input axes are person, model, training condition, test speed and metric."""

    def __init__(self, means):
        self.means = means
        self.n = len(means)
        self.draws = np.random.default_rng(BOOTSTRAP_SEED).integers(self.n, size=(RESAMPLES, self.n))
        i = np.arange(len(SPEEDS))
        self.single = means[:, :, i, i, 0]
        self.mixed = means[:, :, -1, :, 0]
        self.increment = self.mixed - self.single
        self.individual = 100 * (self.mixed / self.single - 1)
        self.group = 100 * (self.mixed.mean(axis=0) / self.single.mean(axis=0) - 1)
        self.within = 10 * self.mixed.sum(axis=0) <= 11 * self.single.sum(axis=0)
        self.under = 10 * self.mixed < 11 * self.single
        endpoints = {}
        for speed in i:
            for kind, condition in [('single', speed), ('mixed', -1)]:
                for j, metric in enumerate(METRICS[:3]):
                    endpoints[kind, speed, metric] = means[:, :, condition, speed, j]
            endpoints['increment', speed, 'rmse'] = self.increment[:, :, speed]
            endpoints['percent', speed, 'rmse'] = self.individual[:, :, speed]
        self.tests = _paired(endpoints, self.draws)


def _table(header, rows):
    def line(cells):
        return '| ' + ' | '.join(map(str, cells)) + ' |'

    return '\n'.join([line(header), line(['---', *(['---:'] * (len(header) - 1))]),
                      *(line(row) for row in rows)])


def _rates(values):
    return ' / '.join(f'{v:+.2f}%' for v in values)


def _p(value):
    return f'**{value:.4g}**' if value < .05 else f'{value:.4g}'


def _headlines(a):
    actual = [v for k, v in a.tests.items() if k[0] == 'mixed']
    slow = [a.tests['increment', 0, 'rmse', m] for m in range(1, len(MODELS))]
    lower = [name for name, row in zip(NAMES[1:], slow) if row['p_holm'] < .05]
    sizes = '、'.join(f'{name} {v:+.3f}' for name, v in zip(NAMES, a.increment[:, :, 0].mean(axis=0)))
    changes = a.group[0]
    rates = '、'.join(f'{v:.3f}' for v in a.mixed[:, 0].mean(axis=0))
    counts = int(np.all(a.under[:, 0], axis=1).sum())
    worst = a.group.max(axis=1)
    best = '、'.join(name for name, value in zip(NAMES, worst) if value == worst.min())
    return [
        f'**GTCA-Net 的三速混训表现**　慢、常、快的 RMSE 分别为 {rates} rad/s。'
        f'相对同速单训的组均值变化为 {_rates(changes)}，'
        f'{a.within[0].sum()}/3 档不超过 10%。{counts}/{a.n} 人的三档个人增幅均低于 10%。',
        f'**慢速 RMSE 增量**　{sizes} rad/s。'
        + (f'单侧 Holm 校正后，GTCA-Net 的增量显著小于 {"、".join(lower)}。' if lower
           else '单侧 Holm 校正后，没有足够证据表明 GTCA-Net 的慢速增量小于任一基线。'),
        f'**三速混训精度**　按三档速度、三种基线和三项指标共 27 项比较，'
        f'GTCA-Net 有 {sum(r["mean"] > 0 for r in actual)} 项均值更好，'
        f'{sum(r["p_holm"] < .05 for r in actual)} 项通过单侧 Holm 校正。'
        f'按各模型增幅最大的速度档比较，{best} 的组均值 RMSE 增幅最低（{worst.min():+.2f}%）。',
    ]


def _reference(a):
    slow = [a.tests['increment', 0, 'rmse', m]['p_holm'] < .05 for m in range(1, len(MODELS))]
    count = sum(row['p_holm'] < .05 for key, row in a.tests.items() if key[0] == 'mixed')
    supported = '、'.join(name for name, ok in zip(NAMES[1:], slow) if ok) or '无'
    return _table(['GTCA-Net 的结果', 'ULTra-MoCap', 'K2MUSE', '与原结果对照'], [
        ['组均值 RMSE 增幅 ≤ 10% 的速度档数', '3/3', f'{a.within[0].sum()}/3',
         '三档均达标' if a.within[0].all() else '部分速度超过门槛' if a.within[0].any() else '三档均超过门槛'],
        ['慢速 RMSE 增量显著更小的对照', 'CNN-LSTM、MLP', supported,
         '两项均获支持' if slow[0] and slow[2] else '仅一项获支持' if slow[0] or slow[2] else '两项均未获支持'],
        ['混训精度显著更优的比较数', '27/27', f'{count}/27',
         '全部获支持' if count == 27 else '部分获支持' if count else '均未获支持'],
    ])


def _performance(a):
    rows = []
    for name, model in zip(NAMES, a.means.mean(axis=0)):
        for label, matrix in zip((*LABELS, '三速混训'), model):
            cells = [' / '.join(f'{v:.3f}' for v in values) for values in matrix]
            rows.append([name, label, *cells])
    return _table(['模型', '训练条件', *LABELS], rows)


def _changes(a):
    rows = []
    for m, name in enumerate(NAMES):
        for i, label in enumerate(LABELS):
            s, x = a.single[:, m, i], a.mixed[:, m, i]
            lo, hi = _interval(x, a.draws, s)
            rows.append([name, label, f'{s.mean():.3f}', f'{x.mean():.3f}', f'{(x - s).mean():+.3f}',
                         f'{a.group[m, i]:+.2f}% [{lo:+.2f}%, {hi:+.2f}%]',
                         f'{a.individual[:, m, i].mean():+.2f}%', f'{a.under[:, m, i].sum()}/{a.n}'])
    return _table(['模型', '测试速度', '单训', '混训', '增量', '组均值增幅 [95% CI]',
                   '个人增幅均值', '个人增幅 < 10%'], rows)


def _balance(a):
    rows = []
    for m, name in enumerate(NAMES):
        rates = a.group[m]
        rows.append([name, LABELS[rates.argmax()], f'{rates.max():+.2f}%', f'{np.ptp(rates):.2f}',
                     f'{a.within[m].sum()}/3', f'{a.under[:, m].all(axis=1).sum()}/{a.n}'])
    return _table(['模型', '增幅最大档', '最大增幅', '极差（百分点）', '组增幅 ≤ 10%', '个人三档均 < 10%'], rows)


def _gtca_ci(a):
    rows = []
    for i, label in enumerate(LABELS):
        cells = []
        for x in [*a.means[:, 0, -1, i, :3].T, a.increment[:, 0, i]]:
            lo, hi = _interval(x, a.draws)
            cells.append(f'{x.mean():.3f} [{lo:.3f}, {hi:.3f}]')
        rows.append([label, *cells])
    return _table(['测试速度', 'RMSE', 'NRMSE', 'R²', 'RMSE 增量'], rows)


def _comparisons(a, kind):
    rows = []
    extra = kind in ('increment', 'percent')
    for (condition, i, metric, m), row in a.tests.items():
        if kind != condition:
            continue
        low, high = row['ci']
        effect = f'{row["mean"]:+.3f} [{low:+.3f}, {high:+.3f}]'
        cells = [LABELS[i], NAMES[m]]
        if not extra:
            cells.append('R²' if metric == 'r2' else metric.upper())
        cells.extend([effect, f'{row["positive"]}/{a.n}', f'{row["p"]:.4g}',
                      _p(row['p_holm']), _p(row['p_two_holm'])])
        rows.append(cells)
    header = ['速度', '基线', *([] if extra else ['指标']), '均值差 [95% CI]', 'GTCA 更优',
              '单侧 p', '单侧 Holm p', '双侧 Holm p']
    return _table(header, rows)


def _details(summary, *parts):
    return '\n\n'.join([f'<details>\n<summary>{summary}</summary>', *parts, '</details>'])


def _results(people, means):
    a = Analysis(means)
    sensitivity = Analysis(np.delete(means, people.index('P11'), axis=0))
    individuals = _table(['受试者', *NAMES], [
        [person, *(_rates(x) for x in row)] for person, row in zip(people, a.individual)])
    return [*_headlines(a), _reference(a)], [
        '## 训练条件与测试速度矩阵',
        '每格依次为 RMSE / NRMSE / R² / 误差标准差 / Pearson r。RMSE、误差标准差和 RMSE 增量的单位为 rad/s。'
        'NRMSE 为 RMSE 除以同一测试段真实角速度的 RMS。各指标先在每人内平均共同种子，再对受试者等权平均。',
        _performance(a),
        '## 三速混训相对同速单训的变化',
        '固定测试速度，增量取混训 RMSE 减同速单训 RMSE。组均值增幅为 100% ×（混训均值 ÷ 单训均值 − 1）。'
        '个人增幅先在每人内计算，再做人数统计和等权平均。负值表示误差下降。按未舍入值判断组均值增幅 ≤ 10% 和个人增幅 < 10%。',
        _changes(a),
        '三档组均值增幅的最大值衡量最不利速度的代价，极差衡量三档差异。两项越小表示混训代价越低或越均衡。'
        '判断解码精度时还需结合混训 RMSE。',
        _balance(a),
        _details('逐人 RMSE 增幅，依次为慢速 / 常速 / 快速', individuals),
        '### GTCA-Net 混训均值及逐项 95% 置信区间',
        _gtca_ci(a),
        '## 与三种基线的配对检验',
        '配对单位为受试者。各项差值均以正值表示 GTCA-Net 更好，R² 取 GTCA-Net 减基线，其他指标取基线减 GTCA-Net。'
        f'置信区间按受试者配对重采样 {RESAMPLES:,} 次（种子 {BOOTSTRAP_SEED}），'
        '取第 2.5 和 97.5 百分位数。组均值增幅在每次重采样后重新计算。',
        '精度和绝对增量使用精确 Wilcoxon 符号秩检验，剔除零差并对并列值取平均秩。'
        '个人相对增幅比较用配对均值的精确符号翻转检验。两类检验均假定受试者独立，零假设下差值关于零对称。'
        '单侧备择假设为 GTCA-Net 更优。精度按训练方式和测试速度分六族，每族三种基线 × 三项指标。'
        '绝对增量与个人增幅各自按三种基线 × 三档速度校正。各族另做双侧检验和 Holm 校正，用于敏感性分析。'
        '粗体为族内 Holm p < 0.05。',
        '### 混训 RMSE 绝对增量差（rad/s）',
        _comparisons(a, 'increment'),
        _details('混训 RMSE 个人相对增幅差（百分点）', _comparisons(a, 'percent')),
        _details('三速混训的 27 项精度比较', _comparisons(a, 'mixed')),
        _details('同速单训的 27 项精度比较', _comparisons(a, 'single')),
        '## 排除 P11 的敏感性分析',
        f'保留相同种子与测试周期，移除 P11 后对其余 {sensitivity.n} 人重新汇总和校正。',
        *_headlines(sensitivity),
        _details('排除 P11 后的三档变化、平衡性及配对比较',
                 _changes(sensitivity), _balance(sensitivity),
                 '混训 RMSE 绝对增量差（rad/s）', _comparisons(sensitivity, 'increment'),
                 '三速混训精度', _comparisons(sensitivity, 'mixed')),
    ]


def write_report(run, report_path, intro):
    """Write a fresh report, disclosing the paired seed subset for interim releases."""
    target = Path(report_path)
    if target.exists():
        raise FileExistsError(target)
    people, seeds, completed, planned, means = _read(Path(run))
    stage = len(seeds) < 5
    title = '阶段结果' if stage else '第一阶段结果汇总'
    lines = [f'# K2MUSE 右膝跨速度肌电解码{title}',
             f'正式预算为 19 人 × 4 个模型 × 4 种训练条件 × 5 个种子，共 {planned:,} 次拟合，每次 5,000 步。'
             f'已有 {completed:,}/{planned:,} 次拟合完成三档测试。']
    if means is None:
        lines.append('尚无一个种子完成全部受试者、模型和训练条件的三档测试，暂不汇总性能。')
        results = []
    else:
        lines.append(f'本次配对分析纳入全部 19 人共同完成的 {len(seeds)} 个种子'
                     f'（{", ".join(map(str, seeds))}），共 {len(seeds) * planned // 5:,} 次拟合。'
                     + ('其余种子暂未纳入。阶段统计仅供跟踪，最终判断以五个种子的结果为准。' if stage else ''))
        headlines, results = _results(people, means)
        lines.extend(headlines)
    lines.extend([intro.strip(), *results])
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n\n'.join(lines) + '\n')
    return target
