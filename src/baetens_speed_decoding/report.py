"""Report same-speed penalties separately from cross-speed transfer."""

import os
from pathlib import Path

import numpy as np

from src.k2muse_speed_decoding.evaluation import (
    BOOTSTRAP_SEED, RESAMPLES, _changes, _comparisons, _details, _gtca_ci,
    _p, _performance, _rates, _table,
)
from .analysis import LABELS, NAMES


ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / 'docs/report'
PLAN = 'Baetens-2026右膝双路跨速度肌电解码报告.md#双路跨速度实验方案'
REFERENCE = 'K2MUSE右膝跨速度肌电解码报告.md#双路原版对照实验'
NOTES = {'Subject11': 'CH8 偏外侧', 'Subject13': 'CH4–CH8 未剃毛', 'Subject16': 'CH4–CH8 未剃毛'}


def _peak(changes):
    high = max(changes)
    if high <= 0:
        return '无上升'
    speeds = [label for label, x in zip(LABELS, changes) if x == high]
    return '、'.join(speeds) + ('并列' if len(speeds) > 1 else '')


def _supported(model, kind):
    return all(row['p_holm'] < .05 and row['mean'] > 0 for row in model[kind])


def _ci(row, digits=2):
    lo, hi = row['ci']
    return f'{row["mean"]:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]'


def _summary(a):
    def describe(test, metric):
        models = [n for n, v in zip(NAMES, a.slow) if test(v)]
        if not models:
            return f'四个模型中，没有一个在慢速下的{metric}最大且为正。'
        label = '四个模型' if len(models) == len(NAMES) else '、'.join(models) + ' '
        return f'{label}的{metric}在慢速下最大。'

    def evidence(kind, metric):
        models = [n for n, v in zip(NAMES, a.slow) if _supported(v, kind)]
        if not models:
            return f'按{metric}，没有模型通过全部三项检验。'
        return f'按{metric}，{"、".join(models)} 的检验结果支持慢速上升最多。'

    relative, absolute = (any(_supported(r, k) for r in a.slow) for k in ('relative', 'absolute'))
    finding = (evidence('relative', '个人相对增幅') + evidence('absolute', '绝对增量')
               if relative or absolute else
               '相对增幅和绝对增量两种口径下，均无模型通过全部三项检验。现有证据不足以确认慢速上升最多。')
    gtca = a.slow[0]
    slow, normal, fast = gtca['relative']
    mixed_r2 = a.means[:, :, -1, :, 2].mean(axis=0)
    below = [label for label, values in zip(LABELS, mixed_r2.T) if (values < 0).all()]
    accuracy = []
    if below:
        accuracy.append(f'**绝对精度**　{"、".join(below)}测试中，四个混训模型的受试者平均 R² 均低于零。'
                        '以每人每档测试真值的均值作为常数预测时，R² 为零。'
                        '这些速度下，即使混训相对单训的误差增幅较小，模型的角速度解码精度仍然有限。')
    return [
        '**组均值排序**　' + describe(lambda r: r['group_worst'], ' RMSE 相对增幅')
        + describe(lambda r: all(t['mean'] > 0 for t in r['absolute']), '绝对增量（rad/s）'),
        '**受试者配对证据**　' + finding,
        f'GTCA-Net 的慢速误差在 {slow["positive"]}/{a.n} 人中上升，其中 {gtca["relative_n"]} 人在慢速的增幅最大。'
        f'慢速个人增幅均值为 {slow["mean"]:+.2f}%（单侧 Holm p = {slow["p_holm"]:.4g}，'
        f'双侧 Holm p = {slow["p_two_holm"]:.4g}）。慢速与常速、快速的个人增幅差均值分别为 '
        f'{normal["mean"]:+.2f}、{fast["mean"]:+.2f} 个百分点，单侧 Holm p 分别为 '
        f'{normal["p_holm"]:.4g} 和 {fast["p_holm"]:.4g}。',
        f'**GTCA-Net**　慢、常、快三档的混训 RMSE 分别为 '
        + '、'.join(f'{v:.3f}' for v in a.mixed[:, 0].mean(axis=0))
        + f' rad/s。相对同速单训，三档组均值变化为 {_rates(a.group[0])}，'
        f'{a.within[0].sum()}/3 档增幅不超过 10%。'
        f'[K2MUSE 双路实验]({REFERENCE})的对应增幅为 +13.91% / +3.89% / +6.77%。'
        '两套数据的步速定义与试次划分不同，此处只对照变化方向与大小。',
        *accuracy,
    ]


def _ranking(a):
    rows = []
    for m, (name, model) in enumerate(zip(NAMES, a.slow)):
        raw = a.increment[:, m].mean(axis=0)
        rows.append([name, _rates(a.group[m]), _peak(a.group[m]),
                     ' / '.join(f'{v:+.3f}' for v in raw), _peak(raw),
                     f'{model["relative_n"]}/{a.n} · {model["seed_group_n"]}/{len(a.seeds)}',
                     f'{model["absolute_n"]}/{a.n} · {model["seed_absolute_n"]}/{len(a.seeds)}'])
    return _table(['模型', '相对增幅', '最大增幅档', '绝对增量（rad/s）', '最大增量档',
                   '慢速增幅最大（人 · 种子）', '慢速增量最大（人 · 种子）'], rows)


def _inference(a, scale):
    header = ['模型', '比较量', '均值 [95% CI]', '正值人数', '单侧 p', '单侧 Holm p', '双侧 Holm p']
    rows = []
    for name, model in zip(NAMES, a.slow):
        if scale == 'threshold':
            entries = [('慢速超阈差', model[scale])]
        else:
            entries = zip(('慢速', '慢速 − 常速', '慢速 − 快速'), model[scale])
        for label, row in entries:
            rows.append([name, label, _ci(row, 2 if scale == 'relative' else 3),
                         f'{row["positive"]}/{a.n}', f'{row["p"]:.4g}',
                         _p(row['p_holm']), _p(row['p_two_holm'])])
    return _table(header, rows)


def _slow_evidence(a):
    groups = _table(['模型', '慢速增幅（%）', '慢速 − 常速（百分点）', '慢速 − 快速（百分点）'],
                    [[n, *map(_ci, r['group'])] for n, r in zip(NAMES, a.slow)])
    seeds = _table(['种子', *NAMES], [
        [seed, *(f'{_peak(r["seed_group"][i])} / {_peak(r["seed_absolute"][i])}' for r in a.slow)]
        for i, seed in enumerate(a.seeds)])
    return [
        '## 慢速试次的误差上升最多吗？',
        '每人每档使用同一留出试次，比较三速混训与该档单训。先在每人内平均五个种子的 RMSE，'
        '再对 14 人等权平均。相对增幅取 100% ×（混训组均值 / 单训组均值 − 1），绝对增量取混训减单训。'
        '正值表示误差上升。慢速上升最多要求慢速变化为正且严格大于另外两档。',
        '下表三元组依次为慢速 / 常速 / 快速。人数按个人变化排序，种子数按每个种子的组均值变化排序。',
        _ranking(a),
        _details('各随机种子下误差上升最多的速度档，依次为相对增幅 / 绝对增量', seeds),
        '### 组均值增幅与档间差',
        '方括号内为逐项 95% 置信区间，未对多重比较调整。按人配对自助重采样 '
        f'{RESAMPLES:,} 次（种子 {BOOTSTRAP_SEED}），每次重算比值与档间差，取第 2.5 和 97.5 百分位数。'
        '档间差为正表示慢速增幅更大。',
        groups,
        '### 个人相对增幅的配对检验',
        '对每人分别计算三档相对增幅，再对个人增幅或档间差求均值。这里每人的百分比权重相同，'
        '与上表先对 RMSE 求组均值再算百分比的结果可能不同。慢速一行以 % 表示，档间差以百分点表示。',
        '逐项检验配对均值是否大于零。以 14 人为独立单位，在零假设下假定差值关于零对称，'
        '使用精确符号翻转检验。相对增幅、绝对增量各按 4 模型 × 3 项比较作一次 Holm 校正。'
        '同一模型三项单侧校正 p 均小于 0.05 才判为支持。双侧检验另行校正，粗体标出校正 p < 0.05。',
        _inference(a, 'relative'),
        '### 绝对增量的配对检验（rad/s）',
        '单训 RMSE 较小时，同样的绝对增量会产生更高的百分比。以下按角速度原单位复核排序。',
        _inference(a, 'absolute'),
    ]


def _performance_section(a):
    balance = _table(['模型', '三档最大增幅', '极差（百分点）', '组增幅 ≤ 10%', '个人三档均 < 10%'],
                     [[name, f'{x.max():+.2f}%', f'{np.ptp(x):.2f}', f'{a.within[m].sum()}/3',
                       f'{a.under[:, m].all(axis=1).sum()}/{a.n}'] for m, (name, x) in enumerate(zip(NAMES, a.group))])
    people = _table(['受试者', *NAMES, '采集备注'],
                    [[p, *map(_rates, row), NOTES.get(p, '—')] for p, row in zip(a.people, a.individual)])
    return [
        '## 各档单训与混训的绝对误差和 10% 目标',
        '单训与混训列均为 RMSE，误差及其增量的单位为 rad/s。按未舍入值判断阈值。',
        _changes(a), balance,
        '慢速超阈差为每人慢速混训 RMSE 减去同速单训 RMSE 的 1.10 倍，单位为 rad/s。'
        '在四个模型间校正单侧精确符号翻转检验。超阈检验不显著，仍不能据此认定总体满足 10% 目标。',
        _inference(a, 'threshold'),
        _details('个人 RMSE 增幅与采集备注，依次为慢速 / 常速 / 快速', people),
        _details('GTCA-Net 混训精度与增量的逐项 95% 置信区间', _gtca_ci(a)),
        '## 训练条件与测试速度矩阵',
        '行表示训练条件，速度列表示测试档。三个单训行的非对角格体现跨速度迁移。'
        '每格依次为 RMSE / NRMSE / R² / 误差总体标准差 / Pearson r。'
        'NRMSE 为 RMSE 除以真值 RMS。RMSE 和误差标准差的单位为 rad/s。',
        _performance(a),
    ]


def _baselines(a):
    precision = [t for k, t in a.tests.items() if k[0] == 'mixed']
    better = [name for i, name in enumerate(NAMES[1:], 1)
              if a.tests['increment', 0, 'rmse', i]['p_holm'] < .05]
    return [
        '## GTCA-Net 与三种基线',
        f'混训的 27 项精度比较中，GTCA-Net 有 {sum(t["mean"] > 0 for t in precision)} 项均值更优，'
        f'{sum(t["p_holm"] < .05 for t in precision)} 项通过单侧校正，'
        f'{sum(t["p_two_holm"] < .05 for t in precision)} 项双侧校正后有显著差异。'
        + ('GTCA-Net 的慢速绝对增量显著小于 ' + '、'.join(better) + '。' if better else
           '未发现 GTCA-Net 的慢速绝对增量显著小于任一基线。'),
        '正差表示 GTCA-Net 更优。R² 取 GTCA-Net 减基线，其余取基线减 GTCA-Net。'
        '精度和绝对增量用精确 Wilcoxon 符号秩检验，剔除零差，并列取平均秩。'
        '个人相对增幅用配对均值的精确符号翻转检验。单侧备择为 GTCA-Net 更优。'
        '精度按训练方式与速度分六族，每族 3 基线 × 3 指标。两类增量各 3 基线 × 3 档为一族。'
        '单侧与双侧分别作 Holm 校正。',
        *[_details(title, _comparisons(a, kind)) for kind, title in (
            ('increment', '混训引起的绝对增量差（rad/s）'), ('percent', '个人相对增幅差（百分点）'),
            ('mixed', '三速混训精度'), ('single', '同速单训精度'))],
    ]


def markdown(a, run, cfg, checked, plot_name):
    def link(label, path):
        relative = Path(os.path.relpath(path, REPORTS)).as_posix().replace(' ', '%20')
        return f'[{label}]({relative})'

    return '\n\n'.join([
        '# Baetens-2026 右膝双路跨速度肌电解码结果',
        *_summary(a),
        f'![各档混训误差变化、相对增幅差与绝对增量差](figures/{plot_name})',
        '图 a 为混训相对同速单训的组均值变化，虚线标出 10%。图 b 为相对增幅差（百分点），'
        '图 c 为绝对增量差（rad/s）。两图均用蓝色方块表示慢速减常速，绿色三角表示慢速减快速。'
        '竖直实线标出零点，横线为 14 人配对自助法逐项 95% 置信区间。',
        *_slow_evidence(a), *_performance_section(a), *_baselines(a),
        '## 数据、训练与复核',
        f'按[实验方案]({PLAN})剔除任一档有效周期少于 10 个的整名受试者，保留 14 人、208 条试次、622 个周期。'
        '逐人逐档按 Rep 编号留出末次测试、倒数第二次验证。训练 / 验证 / 测试分别为 368 / 130 / 124 个周期，'
        '对应 21,121 / 7,337 / 6,937 个窗口。慢、常、快测试窗分别有 3,480、2,138、1,319 个。'
        '每人每档仅测试一次独立行走，推断范围为同一受试者跨试次的离线解码。',
        '输入为 RF（CH6）与 BF（CH8），通道侧别和电压单位未注明。1 kHz 肌电逐段做 20–450 Hz 双向带通，'
        '二倍插值后取标签前 200 ms 共 400 点，步长 20 ms。右膝角度按 100 Hz 用 21 点三阶 SG 求导，屈膝为正。'
        '仅在训练池拟合标准化参数。四模型各用 0–4 五个种子，Adam 更新 5,000 步，每 50 步验证并保留验证 MSE 最低点。'
        '混训按三速等权采样与验证，每档抽样次数约为单训的三分之一。'
        'GTCA-Net 混训按 11∶14∶11 加权三档 RMSE，其余使用 MSE。效应包含训练分配、损失和选步方式的共同影响。',
        f'本轮使用 {cfg["gpu"]}，复核全部 {checked:,} 份检查点和 {checked*3:,} 组测试结果。'
        '从锁定的分区清单与原始信号重建各 Rep 的窗口，复算标准化参数、抽样顺序摘要、验证最优步、逐窗预测及指标。',
        ' · '.join([link('运行清单', run/'manifest.json'), link('逐种子指标', run/'metrics.csv'),
                    link('检查点与预测', run/'fits'), link('周期划分', ROOT/cfg['splits']),
                    link('训练入口', ROOT/'scripts/baetens_speed_train.py'),
                    link('评估入口', ROOT/'scripts/baetens_speed_report.py')]),
    ]) + '\n'
