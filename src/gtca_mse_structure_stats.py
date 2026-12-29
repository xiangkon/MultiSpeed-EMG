"""Paired structural effects under MSE and their changes across loss functions."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.bham_speed_decoding.analysis import holm, signed_rank
from src.gtca_ablation_evaluation import LABELS, METRICS, NAMES, read
from src.gtca_ablations import ROOT, u
from src.gtca_mse_structure import BASE, GROUPS, SPEC


SPEEDS = {'ultra': ('slow', 'normal', 'fast'), 'bham': ('slow', 'fast')}
SCORES = {'rmse': 'RMSE', 'nrmse': 'NRMSE', 'r2': 'R²'}
HEADING = '## GTCA-Net 全批次 MSE 结构消融实验（5,000 步上限）'


def _index(rows, expected):
    keyed = {(r['dataset'], r['subject'], int(r['seed']), r['speed'], r['group']): r
             for r in rows}
    if len(rows) != expected or len(keyed) != expected:
        raise ValueError(f'Expected {expected} unique test records, got {len(rows)} rows and {len(keyed)} keys')
    return keyed


def _paired_data(rows, base):
    """Check the historical A5 control and test grids before pooling the five seeds."""
    audit = u.read_json(base / 'evaluation.json')
    if (audit['manifest'] != u.sha256(base / 'manifest.json')
            or audit['outputs']['metrics.csv'] != u.sha256(base / 'metrics.csv')):
        raise ValueError('Archived ablation manifest or metrics changed')
    archive = u.read_json(base / 'manifest.json')
    if (list(GROUPS) != archive['groups'][:-1] or archive['groups'][-1] != 'A5'
            or any(SPEC[k] != archive['spec'][k] for k in
                   ('updates', 'validation_interval', 'statistics_seed', 'bootstrap'))):
        raise ValueError('Structural variants or statistical protocol do not match the archive')
    old = _index(read(base / 'metrics.csv'), 2400)
    new = _index(rows, 2000)
    paired = {}
    for dataset, speeds in SPEEDS.items():
        cfg = archive['configs'][dataset]
        people, seeds = cfg['subjects'], cfg['seeds']
        if (seeds != list(range(5)) or len(set(people)) != len(people)
                or (dataset == 'ultra' and people != [f'P{i:02d}' for i in range(2, 14)])
                or (dataset == 'bham' and len(people) != 22)):
            raise ValueError(f'Unexpected participants or seeds for {dataset}')
        for speed in speeds:
            # Axes are loss, group, participant, seed and metric, with A5 as MSE Full.
            tensor = np.empty((2, len(GROUPS), len(people), len(seeds), len(METRICS)))
            for i, person in enumerate(people):
                for k in seeds:
                    key = (dataset, person, k, speed)
                    a5 = old[key + ('A5',)]
                    count, rms = int(a5['windows']), float(a5['target_rms'])
                    if count <= 0 or not np.isfinite(rms) or rms <= 0:
                        raise ValueError(f'Invalid held-out segment: {key}')
                    for j, group in enumerate(GROUPS):
                        for loss, grid in enumerate((old, new)):
                            r = grid[key + (group,)]
                            if (int(r['windows']) != count or int(r['step']) not in range(50, 5001, 50)
                                    or not np.isclose(float(r['target_rms']), rms, rtol=1e-7, atol=1e-9)):
                                raise ValueError(f'Test segment or step mismatch: {key} {group}')
                            tensor[loss, j, i, k] = [float(r[m]) for m in METRICS]
                    if (int(new[key + ('Full',)]['step']) != int(a5['step'])
                            or not np.allclose(tensor[1, 0, i, k], [float(a5[m]) for m in METRICS],
                                               rtol=0, atol=1e-7)):
                        raise ValueError(f'MSE Full differs from the archived A5 control: {key}')
            if not np.isfinite(tensor).all() or (tensor[..., :2] < 0).any():
                raise ValueError(f'Invalid metrics: {dataset}/{speed}')
            paired[dataset, speed] = tensor.mean(axis=3)
    return paired


@dataclass
class _Test:
    mean: float
    low: float
    high: float
    positive: int
    n: int
    p: float
    adjusted: float = 1.

    @property
    def interval(self):
        return f'{self.mean:+.5f} [{self.low:.5f}, {self.high:.5f}]'

    @property
    def count(self):
        return f'{self.positive}/{self.n}'


def _contrasts(paired):
    """Estimate Full advantage with MSE and the change from the default loss."""
    means, tests, default = {}, {}, {}
    directions = np.array([1, 1, -1])  # variant − Full for errors, Full − variant for R²
    for (dataset, speed), values in paired.items():
        n = values.shape[2]
        draws = np.random.default_rng(SPEC['statistics_seed']).integers(n, size=(SPEC['bootstrap'], n))
        means[dataset, speed] = values[1].mean(axis=1)
        # First form the two within-subject effects, then difference the paired effects.
        effects = (values[:, 1:] - values[:, :1]) * directions
        for j, group in enumerate(GROUPS[1:]):
            for m, metric in enumerate(METRICS):
                key = (metric, dataset, speed, group)
                old, mse = effects[:, j, :, m]
                default[key] = old.mean()
                for kind, delta in (('mse', mse), ('interaction', mse - old)):
                    lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
                    tests[kind, *key] = _Test(delta.mean(), lo, hi, int((delta > 0).sum()),
                                              n, signed_rank(delta))
    # Each metric has two distinct families of 20 comparisons, including both datasets.
    for kind in ('mse', 'interaction'):
        for metric in METRICS:
            family = [t for key, t in tests.items() if key[:2] == (kind, metric)]
            if len(family) != 20:
                raise ValueError(f'Expected 20 comparisons for {kind}/{metric}')
            for t, p in zip(family, holm([t.p for t in family])):
                t.adjusted = p
    return means, tests, default


def _p(x):
    return f'{x:.3g}' if x < .00001 else f'{x:.5f}'


def _mean_table(means, dataset, speeds):
    lines = [f'### {LABELS[dataset]} 全批次 MSE 混训精度', '',
             '| 编号 | 配置 | ' + ' | '.join(LABELS[v] for v in speeds) + ' |',
             '| --- | --- |' + ' ---: |' * len(speeds)]
    for j, (group, name) in enumerate(zip(GROUPS, NAMES)):
        cells = []
        for speed in speeds:
            values = means[dataset, speed]
            best = (values[:, 0].min(), values[:, 1].min(), values[:, 2].max())
            cells.append(' / '.join(f'**{x:.5f}**' if x == b else f'{x:.5f}'
                                    for x, b in zip(values[j], best)))
        lines.append(f'| {group}-MSE | {name} | ' + ' | '.join(cells) + ' |')
    return lines + ['']


def _comparisons(kind, metric, tests, default):
    interaction = kind == 'interaction'
    title = SCORES[metric] + (' 结构与损失的交互' if interaction else ' 结构消融配对差')
    lines = ['<details>', f'<summary>{title}</summary>', '']
    if interaction:
        header = '默认损失下的差 | MSE 下的差 | 差中差 [95% CI] | 差中差为正人数'
    else:
        header = '均值差 [95% CI] | Full-MSE 更优人数'
    lines += [f'| 数据集 | 速度 | 变体 | {header} | 原始 p | Holm p |',
              '| --- | --- | --- |' + ' ---: |' * (6 if interaction else 4)]
    for (test, measure, dataset, speed, group), result in tests.items():
        if (test, measure) != (kind, metric):
            continue
        row = f'| {LABELS[dataset]} | {LABELS[speed]} | {group} | '
        if interaction:
            key = (metric, dataset, speed, group)
            row += f'{default[key]:+.5f} | {tests["mse", *key].mean:+.5f} | '
        p = _p(result.adjusted)
        if result.adjusted < .05:
            p = f'**{p}**'
        lines.append(f'{row}{result.interval} | {result.count} | {_p(result.p)} | {p} |')
    return lines + ['', '</details>', '']


def _a3_result(tests, default):
    # A mean direction change alone does not establish a change in structural effect.
    changes, interactions = [], []
    for speed in SPEEDS['bham']:
        key = ('rmse', 'bham', speed, 'A3')
        mse = tests['mse', *key]
        direction = '低于' if mse.mean < 0 else ('高于' if mse.mean > 0 else '等于')
        shift = '仍' if np.sign(mse.mean) == np.sign(default[key]) else '转为'
        significance = '显著' if mse.adjusted < .05 else '未达显著'
        changes.append(f'{LABELS[speed]}档{shift}{direction}完整模型（{significance}）')
        if tests['interaction', *key].adjusted < .05:
            interactions.append(LABELS[speed])
    if interactions:
        result = '、'.join(interactions) + '档的编码块消融效应随损失函数显著变化'
    else:
        result = '两档均未检出损失函数与编码块之间的显著交互'
    return 'BHaM 改用 MSE 后，A3 的平均 RMSE 在' + '，'.join(changes) + '。经 Holm 校正，' + result + '。'


def _summary(tests):
    """Report only findings common to all three metrics in the same speed strata."""
    common = {}
    for group in GROUPS[1:]:
        where = [(ds,v) for ds,speeds in SPEEDS.items() for v in speeds
                 if all(tests['mse',m,ds,v,group].adjusted < .05 and
                        tests['mse',m,ds,v,group].mean > 0 for m in METRICS)]
        if where:
            scope = ('两库全部五个速度档' if len(where) == 5 else
                     '、'.join(f'{LABELS[d]} {LABELS[v]}档' for d,v in where))
            common.setdefault((scope, len(where)), []).append(group)
    lines = []
    for scope, n in sorted(common, key=lambda e: -e[1]):
        labels = common[scope, n]
        if labels == ['A4']:
            lines.append(f'移除全窗注意力、仅保留窗末特征（A4）后，{scope}的 RMSE 和 NRMSE 均显著升高，R² 均显著降低。')
        else:
            change = '或'.join(f'{NAMES[GROUPS.index(g)]}（{g}）' for g in labels)
            lines.append(f'{change}后，{scope}的三项指标均显著变差。')
    if not any(v.adjusted < .05 for key, v in tests.items() if key[0] == 'interaction'):
        lines.append('三项指标均未检出结构改动与损失函数之间的显著交互。')
    return ''.join(lines)


def build_section(rows, output_dir: Path) -> str:
    """Return a report section without writing any files. Require the complete paired run."""
    paired = _paired_data(rows, BASE)
    means, tests, default = _contrasts(paired)
    lines = [HEADING, '', _summary(tests), '',
             'Full-MSE 复用上一轮统一输入标准化的 A5。A1–A4 沿用上文的四种结构改动。五组均对每批 64 个窗口的角速度误差平方取平均。'
             '同一受试者和种子共用数据划分、肌电标准化参数和逐步抽样索引。每 50 步验证一次，选择各档验证 MSE 等权均值首次最低的检查点。', '',
             'ULTra 纳入 P02–P13 共 12 人，BHaM 纳入 22 人。先在每人每档内平均种子 0–4 的测试指标，再对受试者等权平均。'
             '每格依次为 RMSE（rad/s）/ NRMSE / R²，粗体表示该档最优均值。配对差使用未舍入的个体结果计算。', '']
    for dataset, speeds in SPEEDS.items():
        lines.extend(_mean_table(means, dataset, speeds))
    lines += ['### BHaM 移除两个编码块后的变化', '',
              '下表列出 A3 相对完整模型的 RMSE 均值差（rad/s），正值表示完整模型误差更低。'
              '差中差取 MSE 下的配对差减去默认损失下的配对差。', '',
              '| 速度 | 默认损失下的差 | MSE 下的差 [95% CI] | Full-MSE 更优人数 | Holm p | 差中差 [95% CI] | 交互 Holm p |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for speed in SPEEDS['bham']:
        key = ('rmse', 'bham', speed, 'A3')
        mse, interaction = tests['mse', *key], tests['interaction', *key]
        lines.append(f'| {LABELS[speed]} | {default[key]:+.5f} | {mse.interval} | {mse.count} | '
                     f'{_p(mse.adjusted)} | {interaction.interval} | {_p(interaction.adjusted)} |')
    lines += ['', _a3_result(tests, default), '',
              '### 各结构的配对差与损失函数交互', '',
              'RMSE 和 NRMSE 取变体减完整模型，R² 取完整模型减变体，正值均表示完整模型更优。'
              '在每名受试者内计算两种损失下的结构差，再用 MSE 下的差减去默认损失下的差。'
              '差中差为正表示完整模型相对变体的优势在 MSE 下更大。', '',
              '按受试者进行双侧精确 Wilcoxon 符号秩检验。每项指标的 MSE 结构差和差中差分别对两库 5 档 × 4 个变体做 Holm 校正。'
              f'均值差的逐项 95% CI 取自 {SPEC["bootstrap"]:,} 次受试者配对重抽样（种子 {SPEC["statistics_seed"]}）。', '',
              '| 指标 | Full-MSE 显著更优 | 变体显著更优 | 结构差未达显著 | 交互显著 |',
              '| --- | ---: | ---: | ---: | ---: |']
    for metric in METRICS:
        sig = [v for key, v in tests.items() if key[:2] == ('mse', metric) and v.adjusted < .05]
        wins = sum(t.mean > 0 for t in sig)
        count = sum(v.adjusted < .05 for key, v in tests.items() if key[:2] == ('interaction', metric))
        lines.append(f'| {SCORES[metric]} | {wins} | {len(sig) - wins} | {20 - len(sig)} | {count}/20 |')
    lines += ['', '下列各表中，粗体表示 Holm 校正 p < 0.05。', '']
    for metric in METRICS:
        for kind in ('mse', 'interaction'):
            lines.extend(_comparisons(kind, metric, tests, default))
    url = '../../' + output_dir.relative_to(ROOT).as_posix()
    source = '../../' + BASE.relative_to(ROOT).as_posix()
    links = [f'[默认损失与原 A5 指标]({source}/metrics.csv)']
    links.extend(f'[{name}]({url}/{file})' for name, file in [
        ('MSE 运行清单', 'manifest.json'), ('MSE 逐种子指标', 'metrics.csv'), ('MSE 核查记录', 'evaluation.json')
    ] if (output_dir / file).is_file())
    lines += [' · '.join(links), '']
    return '\n'.join(lines)
