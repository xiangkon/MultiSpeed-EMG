"""Compare five- and two-muscle K2MUSE models on paired Trial01 predictions."""

import csv
import json
from math import isclose
from pathlib import Path

import numpy as np

from src.preprocessing.emg import sha256
from src.ultra_speed_decoding.evaluation import holm
from . import evaluation as ev


def _load(run, channel_count):
    run = Path(run)
    cfg = json.loads((run / 'manifest.json').read_text(encoding='utf-8-sig'))
    people, seeds, fits, budget, means = ev._read(run)
    if seeds != list(range(5)) or fits != budget:
        raise ValueError(f'Expected all five complete seeds in {run}')
    if len(set(cfg['channels'])) != channel_count or len(cfg['channels']) != channel_count:
        raise ValueError(f'Expected {channel_count} input channels in {run}')
    path = run / 'metrics.csv'
    if 'metrics_sha256' in cfg and sha256(path) != cfg['metrics_sha256']:
        raise ValueError(f'Changed metrics.csv in {run}')

    # Match the actual test speed too, including each off-diagonal prediction.
    scope = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in ('subject', 'model', 'condition', 'seed', 'speed'))
            if not row.get('windows') or not row.get('schedule_sha256'):
                raise ValueError(f'Missing windows or schedule_sha256 for {key}')
            target_rms = float(row['rmse']) / float(row['nrmse'])
            scope[key] = (int(row['windows']), target_rms, row['schedule_sha256'])
    return cfg, scope, means[np.argsort(people)]


def _aligned(five_run, two_run):
    five, first, x = _load(five_run, 5)
    two, second, y = _load(two_run, 2)
    if set(five['subjects']) != set(two['subjects']) or first.keys() != second.keys():
        raise ValueError('Mismatched subjects or test cells across input configurations')
    if not set(two['channels']).issubset(five['channels']):
        raise ValueError('Two-channel inputs must be a subset of the five muscles')
    if five['sha256'][five['splits']] != two['sha256'][two['splits']]:
        raise ValueError('Mismatched Trial01 splits')
    # Trial metadata include the source EMG, angle and event digests.
    if 'dataset' in five or 'dataset' in two:
        a = five['sha256'].get(f'{five.get("dataset")}/trials.csv')
        b = two['sha256'].get(f'{two.get("dataset")}/trials.csv')
        if not a or a != b:
            raise ValueError('Mismatched Trial01 source files')
    for key, (count, rms, schedule) in first.items():
        other_count, other_rms, other_schedule = second[key]
        if count != other_count:
            raise ValueError(f'Mismatched test windows for {key}')
        if not isclose(rms, other_rms, rel_tol=1e-9, abs_tol=1e-10):
            raise ValueError(f'Mismatched target RMS for {key}')
        if schedule != other_schedule:
            raise ValueError(f'Mismatched schedule_sha256 for {key}')
    return x, y


def _comparisons(five, two, draws, *, percent=False):
    """One Holm family across four models and three speeds. Negative favors five."""
    rows = []
    for m, name in enumerate(ev.NAMES):
        for i, speed in enumerate(ev.LABELS):
            a, b = five[:, m, i], two[:, m, i]
            delta = a - b
            row = dict(model=name, speed=speed, five=a.mean(), two=b.mean(),
                       diff=delta.mean(), ci=ev._interval(delta, draws),
                       lower=int((delta < 0).sum()), p=ev._signed_rank(delta)[1])
            if percent:
                row.update(percent=100 * (a.mean() / b.mean() - 1),
                           percent_ci=ev._interval(a, draws, b))
            rows.append(row)
    for row, adjusted in zip(rows, holm([r['p'] for r in rows])):
        row['holm'] = adjusted
    return rows


def _table(rows):
    relative = 'percent' in rows[0]
    header = ['模型', '步速', '双路', '五路', '五路 − 双路 [95% CI]']
    if relative:
        header.append('相对变化 [95% CI]')
    header.extend(['五路更低', '双侧 p', 'Holm p'])
    cells = []
    for row in rows:
        lo, hi = row['ci']
        values = [row['model'], row['speed'], f'{row["two"]:.3f}', f'{row["five"]:.3f}',
                  f'{row["diff"]:+.3f} [{lo:+.3f}, {hi:+.3f}]']
        if relative:
            lo, hi = row['percent_ci']
            values.append(f'{row["percent"]:+.2f}% [{lo:+.2f}%, {hi:+.2f}%]')
        values.extend([f'{row["lower"]}/19', f'{row["p"]:.4g}', ev._p(row['holm'])])
        cells.append(values)
    return ev._table(header, cells)


def compare_inputs(five_run, two_run) -> str:
    """Return the paired comparison section for the two completed archives."""
    five, two = _aligned(five_run, two_run)
    draws = np.random.default_rng(ev.BOOTSTRAP_SEED).integers(len(five), size=(ev.RESAMPLES, len(five)))
    i = np.arange(len(ev.SPEEDS))
    x, y = five[:, :, -1, :, 0], two[:, :, -1, :, 0]
    mixed = _comparisons(x, y, draws, percent=True)
    increments = _comparisons(x - five[:, :, i, i, 0], y - two[:, :, i, i, 0], draws)
    rates = ev._rates([row['percent'] for row in mixed if row['model'] == 'GTCA-Net'])
    return '\n\n'.join([
        '## 五路扩容与双路原版的配对对照',
        f'**GTCA-Net**　从双路原版改为五路扩容，慢、常、快三档的混训 RMSE 分别变化 {rates}。'
        f'四种模型的 12 项对照中，五路混训 RMSE 均值较低的有 {sum(r["diff"] < 0 for r in mixed)} 项，'
        f'双侧 Holm 校正后差异显著的有 {sum(r["holm"] < .05 for r in mixed)} 项。'
        '两种配置同时改变输入通道数和模型容量，无法将差异单独归因于其中一项。',
        '两组使用相同的 Trial01 划分。按受试者、模型、训练条件、种子和测试速度核对窗口数、真实角速度 RMS '
        '和训练批次索引摘要。每人先平均种子 0–4，再对 19 人等权汇总。'
        f'按受试者配对重采样 {ev.RESAMPLES:,} 次（种子 {ev.BOOTSTRAP_SEED}），取第 2.5 和 97.5 百分位数。'
        '混训 RMSE 差和增量差分别进行双侧精确 Wilcoxon 符号秩检验，各自对 12 项比较做 Holm 校正。'
        '粗体表示校正后 p < 0.05。',
        '### 三速混训 RMSE（rad/s）',
        '差值取五路减双路，负值表示五路误差更低。相对变化为 100% ×（五路组均值 ÷ 双路组均值 − 1），'
        '置信区间在每次重采样中重新计算均值比。',
        _table(mixed),
        '### 混训相对同速单训的 RMSE 增量（rad/s）',
        f'增量取各配置的混训 RMSE 减同速单训 RMSE。五路增量均值较小的有 '
        f'{sum(r["diff"] < 0 for r in increments)}/12 项，双侧 Holm 校正后差异显著的有 '
        f'{sum(r["holm"] < .05 for r in increments)} 项。增量差为负表示五路的混训代价更小。'
        '两组的单训误差也会变化，实际解码精度见上表。',
        _table(increments),
    ])
