"""Subject-paired evaluation of direct angular velocity regression on ULTra-MoCap."""
import csv
import os
from itertools import product
from pathlib import Path

import numpy as np

from .cohort import SUBJECTS
from .data import ROOT, SPEEDS, SPLITS, configured_path, read_json, sha256, verify_dataset
from .evaluation import holm
from .extended_evaluation import H1_METRICS
from .gtca_ablation_evaluation import BOOTSTRAP, _increase, _paired_row
from .gtca_encoding_evaluation import CONDITIONS, KEYS, SEEDS, _subject_means
from .gtca_interval_baselines import _load as load_archived_baselines, _statistics
from .gtca_interval_reuse import load_reuse
from .gtca_loss_evaluation import _read


ARCHIVE = ROOT / 'outputs/ULTra-MoCap/speed_decoding/experiments'
MODELS = {'GTCA-Net': 'gtca', 'CNN-LSTM': 'cnn_lstm', 'CNN': 'cnn', 'MLP': 'mlp'}
LABELS = [s.title() for s in SPEEDS]


def _check_run(manifest, version, dataset_sha, allow_training=False):
    statuses = ('training', 'evaluated') if allow_training else ('evaluated',)
    if (manifest['method_version'] != version or manifest['status'] not in statuses
            or manifest['subjects'] != SUBJECTS or tuple(manifest['conditions']) != CONDITIONS
            or tuple(map(str, manifest['seeds'])) != SEEDS or manifest['dataset_sha256'] != dataset_sha):
        raise ValueError(f'Unexpected experiment protocol for {version}')
    for condition in CONDITIONS:
        config = manifest['training_configs'][condition]
        training = config['training']
        if (config['network']['target_scale_rad_s'] != 1 or training['updates'] != 5000
                or training['validation_interval'] != 50 or tuple(map(str, training['seeds'])) != SEEDS
                or config['training_speeds'] != (list(SPEEDS) if condition == 'mixed' else [condition])):
            raise ValueError(f'Unexpected direct regression setup in {version}, {condition}')
    return manifest['training_configs']['mixed']['training']


def _load(run, gtca_only):
    wave = read_json(run / 'manifest.json')
    options = wave['training_options']
    if (wave['config']['gtca_mixed_rule'] != 'interval_mean'
            or options['gtca']['ablation'] != 'c08_terminal_attention'
            or options['gtca']['trial_loss'] != dict(name='group_rmse', smoothing_rad_s=0.,
                                                     weights=[11 / 36, 14 / 36, 11 / 36])):
        raise ValueError('Expected the selected first-stage GTCA-Net objective')
    path = configured_path(wave['dataset_manifest'])
    dataset_sha = sha256(path)
    data = verify_dataset(path)
    if data['subjects'] != SUBJECTS or dataset_sha != sha256(configured_path(
            read_json(ROOT / 'configs/ultra_speed_decoding/waveform_cohort.json')['dataset_manifest'])):
        raise ValueError('Dataset differs from the first-stage P02–P13 split')
    budgets = [_check_run(wave, 'ultra_direct_rad_s_v1', dataset_sha, gtca_only)]
    historical = {'GTCA-Net': load_reuse(ARCHIVE)[0]['Full']}
    if not gtca_only:
        for key, name in [('cnn', 'cnn_expand'), ('cnn_lstm', 'cnn_lstm')]:
            control = options[key]['control']
            if (control['model'] != name or control['network']['target_scale_rad_s'] != 1
                    or options[key]['trial_loss'] is not None):
                raise ValueError(f'Unexpected baseline configuration for {name}')
        mlp = read_json(run / 'mlp/manifest.json')
        budgets.append(_check_run(mlp, 'ultra_speed_mlp_direct_rad_s_v1', dataset_sha))
        historical.update(load_archived_baselines(ARCHIVE))
    scope, rows, direct, previous = {}, {}, {}, {}
    for label in historical:
        folder = MODELS[label]
        source = run / folder / 'subject_metrics.csv'
        digest = (mlp['evaluation_files'][source.name] if folder == 'mlp'
                  else wave['evaluation_files'][f'{folder}/{source.name}'])
        if digest != sha256(source):
            raise ValueError(f'Changed seed metrics in {source}')
        rows[label] = _read(source, KEYS)
        previous[label] = _subject_means(historical[label], label, scope)
        _subject_means(rows[label], label, scope)
        keys = product(SUBJECTS, CONDITIONS, SEEDS, SPEEDS)
        values = np.array([[float(rows[label][k][m]) for m in H1_METRICS] for k in keys])
        if (not np.isfinite(values).all() or np.any(values[:, 2] < 0)
                or np.any(np.abs(values[:, 4]) > 1 + 1e-12)):
            raise ValueError(f'Invalid error standard deviation or correlation for {label}')
        shape = (len(SUBJECTS), len(CONDITIONS), len(SEEDS), len(SPEEDS), len(H1_METRICS))
        direct[label] = values.reshape(shape).mean(axis=2)
    for (person, speed), (n, _) in scope.items():
        if n != data['scope'][person][speed]['splits']['test']['samples']:
            raise ValueError(f'Incorrect number of test windows for {person}, {speed}')
    return path, data, budgets, rows, direct, previous


def _table(headers, rows):
    def line(values):
        return '| ' + ' | '.join(map(str, values)) + ' |'
    return '\n'.join([line(headers), line(['---', *['---:'] * (len(headers) - 1)]),
                      *(line(row) for row in rows)])


def _single(values):
    """Select each test speed's corresponding single-speed training condition."""
    return np.stack([values[:, i, i] for i in range(len(SPEEDS))], axis=1)


def _rate(new, old):
    return f'{_increase(old, new):+.2f}%' if old > 0 else '—'


def _summary(values, old):
    single, mixed = _single(values)[:, :, 0], values[:, -1, :, 0]
    old_mixed = old[:, -1, :, 0]
    rates = _increase(single.mean(0), mixed.mean(0))
    passing = np.all(_increase(single, mixed) < 10, axis=1)
    names = '、'.join(np.asarray(SUBJECTS)[passing])
    delta = (mixed - old_mixed).mean(0)
    maximum = np.max(np.abs(_increase(old_mixed.mean(0), mixed.mean(0))))
    criteria = ('三档均符合第一阶段低于 10% 的要求。' if np.all(rates < 10)
                else f'其中 {sum(rates < 10)} 档低于 10%。')

    def triple(numbers, fmt):
        return '、'.join(format(x, fmt) for x in numbers)

    return (f'**GTCA-Net 直接回归角速度后，三速混训在 Slow、Normal、Fast 测试集上的 RMSE 分别为 '
            f'{triple(mixed.mean(0), ".3f")} rad/s。** 相对原尺度混训，三档 RMSE 分别变化 '
            f'{triple(delta, "+.4f")} rad/s，最大相对变化幅度为 {maximum:.2f}%。\n\n'
            f'与本次同速单训相比，三档组均值变化率为 **{triple(rates / 100, "+.2%")}**。'
            f'{criteria}按个人计算，{passing.sum()}/12 人三档均低于 10%'
            + (f'（{names}）。' if names else '。'))


def _historical_table(direct, previous, mixed):
    def endpoint(array):
        return (array[:, -1] if mixed else _single(array))[:, :, 0]

    records = []
    differences = []
    for label, values in direct.items():
        new, old = endpoint(values), endpoint(previous[label])
        delta = new - old
        tests = [_paired_row(label, s, 'mixed' if mixed else 'single', 'rmse', delta[:, i])
                 for i, s in enumerate(SPEEDS)]
        adjusted = holm([r['p_raw'] for r in tests])
        for i, (test, p) in enumerate(zip(tests, adjusted)):
            interval = f'{test["mean_difference"]:+.4f} [{test["ci95_low"]:+.4f}, {test["ci95_high"]:+.4f}]'
            a, b = old[:, i].mean(), new[:, i].mean()
            differences.append((label, LABELS[i], b - a, p))
            records.append([label, LABELS[i], f'{a:.4f}', f'{b:.4f}', interval, _rate(b, a),
                            f'{sum(delta[:, i] < 0)}/12', f'{p:.5f}'])
    label, speed, difference, _ = max(differences, key=lambda r: abs(r[2]))
    lower = sum(delta < 0 for _, _, delta, _ in differences)
    significant = [f'{m} 的 {s}' for m, s, _, p in differences if p < .05]
    conclusion = (f'{len(records)} 项配对比较中有 {lower} 项直接回归的组均值更低。'
                  f'均值差的绝对值最大的是 {label} 的 {speed}（{difference:+.4f} rad/s）。')
    if significant:
        conclusion += 'Holm 校正后 p < 0.05 的比较为' + '、'.join(significant) + '。'
    else:
        conclusion += '各项差异均未达到 Holm 校正后的 0.05 显著性水平。'
    headers = ['模型', '测试速度', '原尺度', '直接回归', '均值差 [95% CI]', '变化率', '误差下降人数', 'Holm p']
    return conclusion + '\n\n' + _table(headers, records)


def _changes(direct, previous):
    records, counts = [], []
    for label, values in direct.items():
        single, mixed = _single(values), values[:, -1]
        passing = _increase(single[:, :, 0], mixed[:, :, 0]) < 10
        counts.append([label, *(f'{n}/12' for n in passing.sum(axis=0)), f'{passing.all(axis=1).sum()}/12'])
        old = previous[label]
        old_rates = _increase(_single(old)[:, :, 0].mean(0), old[:, -1, :, 0].mean(0))
        for i, speed in enumerate(LABELS):
            a, b = single[:, i].mean(0), mixed[:, i].mean(0)
            records.append([label, speed, f'{b[0] - a[0]:+.3f}', _rate(b[0], a[0]),
                            f'{old_rates[i]:+.2f}%', f'{_increase(a[0], b[0]) - old_rates[i]:+.2f}',
                            _rate(b[1], a[1]), _rate(b[3], a[3])])
    return [_table(['模型', '测试速度', 'RMSE 增量', 'RMSE 变化率', '原尺度 RMSE 变化率',
                    '变化率差（百分点）', 'NRMSE 变化率', 'R² 变化率'], records),
            '### 个体 RMSE 增幅低于 10% 的人数',
            '按每人的同速单训 RMSE 计算，误差下降也计入。三档均达标要求同一人三档增幅都低于 10%。',
            _table(['模型', *LABELS, '三档均达标'], counts)]


def _subjects(values):
    single, mixed = _single(values)[:, :, 0], values[:, -1, :, 0]
    rates = _increase(single, mixed)
    return _table(['受试者', *LABELS],
                  [[person, *(f'{a:.3f} → {b:.3f}（{r:+.2f}%）' for a, b, r in zip(x, y, z))]
                   for person, x, y, z in zip(SUBJECTS, single, mixed, rates)])


def _training_diagnostics(run):
    """Use the 100 non-overlapping 50-step records of each fit, including the final update."""
    manifest = read_json(run / 'manifest.json')
    ref = configured_path(manifest['config']['reference'])
    if sha256(ref / 'manifest.json') != manifest['reference_sha256']:
        raise ValueError('Changed GTCA-Net reference manifest')
    original = read_json(ref / 'manifest.json')
    rows = []
    for condition, label in zip(CONDITIONS, [*LABELS, '三速混训']):
        records = []
        for person, seed in product(SUBJECTS, SEEDS):
            old = (ref / 'interval_mean/fits' if condition == 'mixed'
                   else Path(original['shared_single_fits']['P05' if person == 'P05' else 'others']))
            part = Path(person) / condition / f'seed_{seed}'
            pair = []
            for root in (old, run / 'gtca/fits'):
                folder = root / part
                fit = read_json(folder / 'result.json')
                history = folder / 'training.csv'
                if sha256(history) != fit['files']['training.csv']:
                    raise ValueError(f'Changed training history for {folder}')
                with history.open(encoding='utf-8-sig', newline='') as stream:
                    steps = list(csv.DictReader(stream))
                best = min(steps, key=lambda r: float(r['validation_mse_rad_s_squared']))
                if ([int(r['step']) for r in steps] != list(range(50, 5001, 50))
                        or int(best['step']) != fit['selected_step']):
                    raise ValueError(f'Unexpected validation steps in {folder}')
                fraction = np.mean([float(r['clip_fraction']) for r in steps])
                pair.append((fraction, fit['selected_step'], fit['schedule_sha256']))
            (old_clip, old_step, old_hash), (new_clip, new_step, new_hash) = pair
            if old_hash != new_hash:
                raise ValueError(f'Different batches for {part}')
            records.append((old_clip, new_clip, old_step, new_step))
        a, b, t, u = np.asarray(records).T
        rows.append([label, f'{a.mean():.2%}', f'{b.mean():.2%}', f'{100*(b-a).mean():+.2f}',
                     f'{np.median(t):,.0f}', f'{np.median(u):,.0f}', f'{(t != u).sum()}/{len(t)}'])
    return _table(['训练条件', '原尺度裁剪率', '直接回归裁剪率', '变化（百分点）',
                   '原尺度选步中位数', '直接回归选步中位数', '选步不同的次数'], rows)


def _baseline_table(rows):
    tests = _statistics(rows['GTCA-Net'], {k: v for k, v in rows.items() if k != 'GTCA-Net'})
    table = {(t['variant'], t['test_speed'], t['condition'], t['metric']): t for t in tests}
    records = []
    for baseline in ('CNN-LSTM', 'CNN', 'MLP'):
        for speed in SPEEDS:
            cells = []
            for condition, metric in [('mixed', 'rmse'), ('mixed', 'nrmse'), ('mixed', 'r2'), ('increment', 'rmse')]:
                row = table[baseline, speed, condition, metric]
                p = row['p_holm_two_sided'] if condition == 'increment' else row['p_holm']
                cells.append(f'{row["mean_difference"]:+.3f}（{p:.5f}）')
            records.append([baseline, speed.title(), *cells])
    return _table(['基线', '测试速度', '混训 RMSE', '混训 NRMSE', '混训 R²', 'RMSE 增量'], records)


def _matrix(values):
    labels = ['仅 ' + label for label in LABELS] + ['三速混训']
    return _table(['训练条件', *LABELS],
                  [[condition, *(' / '.join(f'{x:.3f}' for x in cell) for cell in row)]
                   for condition, row in zip(labels, values.mean(axis=0))])


def _protocol(data, budgets, n_models):
    splits = data['scope']

    def totals(field):
        return [[sum(splits[p][s]['splits'][k][field] for p in SUBJECTS) for k in SPLITS] for s in SPEEDS]

    cycles, windows = totals('cycle_count'), totals('samples')
    totals_row = np.sum(np.column_stack((cycles, windows)), axis=0)
    wave = budgets[0]
    protocol = (f'每名受试者独立训练，每个模型包含三种单速训练和三速混训。使用种子 0–4，'
                f'本报告涵盖 {n_models * len(SUBJECTS) * len(CONDITIONS) * len(SEEDS)} 次拟合。'
                f'每次训练 {wave["updates"]:,} 步，每 {wave["validation_interval"]} 步验证一次。'
                '单训按对应速度的验证 MSE 选最小值，混训按三档验证 MSE 的算术平均值选最小值。'
                f'波形模型使用 Adam，批大小 {wave["batch_size"]}，学习率 {wave["learning_rate"]}，'
                f'梯度范数上限 {wave["gradient_clip"]}。')
    if len(budgets) == 2:
        mlp = budgets[1]
        protocol += (f'MLP 在 CPU 上使用 Adam，批大小 {mlp["batch_size"]}，学习率 {mlp["learning_rate"]}。')
    description = ('GTCA-Net 以双路肌电波形为输入，采用两个门控时序编码块和窗末查询的全窗加性注意力。'
                   '单训使用 MSE。混训均衡抽取三档窗口，先对每档计算 RMSE，再按第一阶段选定的连续速度区间规则加权，'
                   '不加平滑项。')
    if n_models > 1:
        description += ('CNN-LSTM 和 CNN 采用相同时间网格的双路波形，MLP 使用两路整窗 RMS、MAV 和 WL。'
                        '这三种基线的单训与混训均采用 MSE。')
    return ['## 数据划分与训练设置',
            'ULTra-MoCap 纳入 P02–P13 共 12 人、36 条试次，包含 P05，仅排除记录不完整的 P01。按数据配置中的有效运动区间，'
            '先沿时间划分完整周期，再分段进行 20–450 Hz 带通、角速度求导和分窗。'
            'IM EMG4 和 IM EMG5 采样率为 2,000 Hz，窗长 200 ms，步长 20 ms，预测窗末角速度。'
            '输入标准化参数由对应训练池估计。',
            _table(['速度', '训练周期', '验证周期', '测试周期', '训练窗', '验证窗', '测试窗'],
                   [[s, *c, *w] for s, c, w in zip(LABELS, cycles, windows)] + [['合计', *totals_row]]),
            protocol, description,
            r"""$$
\mathcal{L}_{\mathrm{mixed}}=\frac{11R_S+14R_N+11R_F}{36}
$$""",
            '其中 $R_S$、$R_N$、$R_F$ 为当前批次中各档的角速度 RMSE，单位为 rad/s。']


def figure_path(run, directory):
    return directory / 'figures' / 'ultra_first_stage' / run.name / 'gtca_direct_change.png'


def render_report(run: Path, directory: Path, gtca_only=False):
    dataset, data, budgets, rows, direct, previous = _load(run, gtca_only)
    image = figure_path(run, directory)

    def link(label, path):
        if path.drive != directory.drive:
            return f'[{label}]({path.as_uri()})'
        return f'[{label}]({Path(os.path.relpath(path, directory)).as_posix().replace(" ", "%20")})'

    reference = link('第一阶段结果汇总', ROOT / 'docs/report/ULTra-MoCap肘关节跨速度肌电解码报告.md')
    parts = ['# ULTra-MoCap 跨速度肌电解码直接回归角速度实验',
             _summary(direct['GTCA-Net'], previous['GTCA-Net']),
             '## 去掉固定角速度尺度后的变化',
             f'{reference}使用固定尺度 $q=100\\pi/180$ rad/s，将回归头输出乘以 $q$，将训练残差除以 $q$。'
             '本次将配置中的 `target_scale_rad_s` 设为 1.0，直接以 rad/s 解读回归头输出，使用预测值与标签的差计算损失。'
             '本次只重训四个主模型，沿用第一阶段选定的候选 4，不再筛选损失或进行消融。'
             '新旧实验按模型、受试者、训练条件和测试速度配对。先在每人内平均五个种子的测试指标，再对 12 人等权平均。',
             '以下 RMSE 均以 rad/s 计。均值差为直接回归减原尺度，负值代表误差下降。变化率以原尺度均值为分母。'
             '每个模型在每种训练方式下的三档速度构成一组，采用双侧精确 Wilcoxon 符号秩检验及 Holm 校正。'
             f'均值差的逐项 95% 置信区间按受试者配对重采样 {BOOTSTRAP["bootstrap_resamples"]:,} 次，'
             f'取 2.5% 和 97.5% 分位数，随机种子为 {BOOTSTRAP["seed"]}。',
             '!' + link('GTCA-Net 同速单训与三速混训的 RMSE 配对差值', image),
             '图中展示 GTCA-Net 每名受试者的 RMSE 配对差值、12 人均值和均值的 95% 置信区间。'
             '零线对应两个版本的测试误差相同。',
             '### 三速混训', _historical_table(direct, previous, True),
             '### 同速单训', _historical_table(direct, previous, False)]
    if not gtca_only:
        parts.append('GTCA-Net 混训沿用第一阶段候选 4 的主要训练代码。部分 GTCA-Net 单训模型归档后，'
                     '波形训练代码有过重构。CNN-LSTM 与 CNN 也有源文件更新，原报告记录了两种 CNN 在相同批次索引下'
                     '复跑时最佳验证步数的差异。因此，单训及由其计算的混训增幅、两种 CNN 的新旧差异还可能受代码版本影响。')
    parts += ['## 三速混训相对同速单训的变化',
              '固定测试速度，RMSE 增量为混训减同速单训，单位为 rad/s。变化率以同速单训组均值为分母，'
              '变化率差为直接回归减原尺度。所有计算均使用未舍入值。',
              *_changes(direct, previous),
              '### GTCA-Net 逐人结果', '每格为同速单训 RMSE → 混训 RMSE（变化率），误差单位为 rad/s。',
              _subjects(direct['GTCA-Net']),
              '## 训练条件与测试速度矩阵',
              '每格依次为 **RMSE / NRMSE / 误差标准差 / R² / Pearson r**。RMSE 和误差标准差以 rad/s 计。'
              'NRMSE 为每名受试者在对应测试段上的 RMSE 除以真实角速度 RMS。']
    for label, values in direct.items():
        parts += [f'### {label}', _matrix(values)]
    if not gtca_only:
        parts += ['## 直接回归时 GTCA-Net 与基线的配对比较',
                  '每格为均值差（Holm 校正 p 值）。RMSE、NRMSE 和 RMSE 增量取基线减 GTCA-Net，'
                  'R² 取 GTCA-Net 减基线，正值均表示 GTCA-Net 占优。混训三项指标沿用第一阶段的单侧精确 '
                  'Wilcoxon 符号秩检验，每个测试速度校正 9 项比较。RMSE 增量采用双侧检验，三档合计校正 9 项。',
                  _baseline_table(rows)]
    parts += ['## GTCA-Net 的训练过程',
              '每种条件含 12 人 × 5 个种子，共 60 对训练。每对训练的批次索引一致。'
              '裁剪率为 5,000 步中裁剪前梯度总范数超过 1 的比例，表中列出 60 次训练的平均值。'
              '选步为验证 MSE 最小时对应的训练步数。',
              _training_diagnostics(run)]
    sources = [link('数据划分', dataset), link('波形训练清单', run / 'manifest.json')]
    if not gtca_only:
        sources.append(link('MLP 训练清单', run / 'mlp/manifest.json'))
    sources += [link(label + ' 逐种子指标', run / folder / 'subject_metrics.csv')
                for label, folder in MODELS.items() if label in direct]
    parts += [*_protocol(data, budgets, len(direct)), '## 运行记录',
              f'运行目录为 `{run.name}`。历史对照取自{reference}所列归档，按逐种子结果重新汇总。', ' · '.join(sources)]
    if not image.exists():
        from .direct_plot import plot_gtca
        image.parent.mkdir(exist_ok=True, parents=True)
        plot_gtca(run, image, direct=direct['GTCA-Net'], previous=previous['GTCA-Net'])
    if not image.is_file() or not image.stat().st_size:
        raise ValueError(f'Missing figure: {image}')
    return '\n\n'.join(parts) + '\n'
