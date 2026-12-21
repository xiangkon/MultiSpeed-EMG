"""Score the frozen out-of-fold predictions from the second-dataset protocol."""

import csv
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
import torch

from .elbow_cross_dataset import ROOT, SPEEDS, read_json, run_path, write_json
from .elbow_cross_dataset_training import jobs_for, training_plan
from .preprocessing.emg import sha256
from .ultra_speed_decoding import additional_models, control_models, training
from .ultra_speed_decoding.evaluation import BINS, error_metrics, holm, speed_bin, write_csv

MODELS = {'ols': 'OLS', 'mlp': 'MLP', 'cnn_lstm': 'CNN-LSTM'}
PREDICT = {'ols': control_models.predict, 'mlp': training.predict,
           'cnn_lstm': additional_models.predict}
MARGINS = (0., .1, .2, .3)
H2_METRICS = ('nrmse', 'relative_error_difference_rms')
CORE = ('H1_slow_rmse', 'H2_nrmse', 'H2_relative_error_difference_rms')


def checked(path, expected):
    if sha256(path) != expected:
        raise ValueError(f'Hash mismatch: {path}')
    return path


def preflight(run):
    plan = read_json(run / 'plan.json')
    complete = read_json(run / 'complete.json')
    mode = plan['training_mode']
    completion = {'exploratory': 'exploratory_training_completed',
                  'formal': 'trained_pending_evaluation'}
    if (complete['status'] != completion[mode] or complete['training_mode'] != mode
            or complete['held_out_test_used'] or plan['held_out_test_used']
            or complete['completed_groups'] != plan['task_groups']):
        raise ValueError('Completed training manifest is inconsistent')
    manifest_path = checked(Path(plan['dataset_manifest']), plan['dataset_manifest_sha256'])
    frozen = read_json(manifest_path)
    if plan['config'] != frozen['config'] or plan['analysis_ready'] != frozen['analysis_ready']:
        raise ValueError('Training plan does not match the frozen data')
    spec = training_plan(frozen)
    if (spec['task_groups'] != plan['task_groups'] or spec['fits'] != plan['fits']):
        raise ValueError('Model and seed counts do not match the frozen configuration')
    with (run / 'tasks.jsonl').open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    tasks = {row['directory']: row for row in rows}
    expected = {f'{s}/fold_{f}/{c}/{m}' for s, f, c, m in jobs_for(frozen)}
    if len(rows) != len(tasks) or set(tasks) != expected:
        raise ValueError('Missing, duplicate or unexpected training tasks')
    for name, record in tasks.items():
        model = name.split('/')[-1]
        seeds = frozen['config']['models'][model].get('seeds', frozen['config']['training']['seeds'])
        if record['seeds'] != seeds or record['device'] != ('cpu' if model == 'ols' else 'cuda'):
            raise ValueError(f'Unexpected seed or device: {name}')
        folder = run / name
        checked(folder / 'model.pt', record['model_sha256'])
        checked(folder / 'selection_history.csv', record['history_sha256'])
    return plan, manifest_path, frozen, tasks


def read_test(manifest_path, frozen, fold):
    relative = fold['files']['test']
    path = checked(manifest_path.parent / relative, frozen['artifact_sha256'][relative])
    with np.load(path, allow_pickle=False) as bundle:
        return {speed: {key: bundle[f'{speed}_{key}'] for key in
                        ('x', 'sequence', 'time', 'cycle', 'repetition', 'y', 'speed_bin')}
                for speed in SPEEDS}


def predict_folds(run, plan, manifest_path, frozen, tasks, writer):
    grouped, steps = defaultdict(list), defaultdict(list)
    torch.set_num_threads(1)
    evaluation_count = 0
    for subject, subject_folds in frozen['subjects'].items():
        for fold_id, fold in subject_folds.items():
            fold_number = int(fold_id)
            test = read_test(manifest_path, frozen, fold)
            phases = {r['cycle']: r for r in fold['repetitions'] if r['split'] == 'test'}
            for speed, data in test.items():
                cycles = {cycle for cycle, row in phases.items() if row['speed'] == speed}
                if set(data['cycle']) != cycles or not np.array_equal(
                        speed_bin(data['y'], fold['h2_thresholds']), data['speed_bin']):
                    raise ValueError(f'Test windows or frozen thresholds differ for {subject}/{fold_id}/{speed}')
                for time, cycle in zip(data['time'], data['cycle']):
                    phase = phases[cycle]
                    if not phase['flexion_start_s'] - 1e-8 <= time < phase['flexion_stop_s']:
                        raise ValueError(f'Target outside active flexion: {subject}/{fold_id}/{cycle}')
            for condition, speeds in frozen['config']['conditions'].items():
                for model in MODELS:
                    name = f'{subject}/fold_{fold_id}/{condition}/{model}'
                    saved = torch.load(run / name / 'model.pt', map_location='cpu', weights_only=True)
                    if (saved['subject'], saved['fold'], saved['condition'], saved['target_unit'],
                            saved['training_mode'], saved['dataset_analysis_ready']) != (
                            subject, fold_id, condition, 'rad/s', plan['training_mode'], frozen['analysis_ready']):
                        raise ValueError(f'Unexpected checkpoint metadata: {name}')
                    if [model_seed['seed'] for model_seed in saved['models']] != tasks[name]['seeds']:
                        raise ValueError(f'Checkpoint seed mismatch: {name}')
                    for model_seed in saved['models']:
                        if model_seed['model'] != model or model_seed['target_unit'] != 'rad/s':
                            raise ValueError(f'Checkpoint model mismatch: {name}')
                        seed = model_seed['seed']
                        if 'selected_step' in model_seed:
                            steps[model, condition].append(model_seed['selected_step'])
                        evaluation_count += 1
                        for speed in speeds:
                            data = test[speed]
                            prediction = PREDICT[model](model_seed, data['sequence' if model == 'cnn_lstm' else 'x'])
                            actual = data['y']
                            if prediction.shape != actual.shape or not np.isfinite(prediction).all():
                                raise ValueError(f'Invalid prediction shape or values: {name}')
                            start = np.asarray([phases[c]['flexion_start_s'] for c in data['cycle']])
                            stop = np.asarray([phases[c]['flexion_stop_s'] for c in data['cycle']])
                            part = dict(actual=actual, prediction=prediction, time=data['time'],
                                        groups=fold_number * 100 + data['cycle'],
                                        bin=data['speed_bin'], start=start, stop=stop)
                            grouped[model, subject, condition, seed].append((speed, part))
                            writer.writerows((subject, '0.0kg', 'zero_load_recording', speed,
                                              int(cycle), int(repetition), fold_id, model, condition,
                                              seed, time, y, pred, 'active_flexion_candidate',
                                              BINS[label])
                                             for cycle, repetition, time, y, pred, label in zip(
                                                 data['cycle'], data['repetition'], data['time'], actual,
                                                 prediction, data['speed_bin']))
        print(f'{subject}: fold predictions complete', flush=True)
    if evaluation_count != sum(plan['fits'].values()):
        raise ValueError('Prediction count does not match the training plan')
    return grouped, steps


def concatenate(parts):
    return {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}


def persistent_low_count(data, mask):
    same = ((np.diff(data['groups']) == 0) & np.isclose(np.diff(data['time']), .02, atol=1e-8, rtol=0))
    breaks = ~(mask[:-1] & mask[1:] & same)
    starts = np.flatnonzero(mask & np.r_[True, breaks])
    stops = np.flatnonzero(mask & np.r_[breaks, True])
    return int(np.count_nonzero(data['time'][stops] - data['time'][starts] >= .2 - 1e-8))


def metrics(data, mask, relative):
    actual, pred = data['actual'], data['prediction']
    out = error_metrics(actual, pred, data['time'], data['groups'], mask, relative=relative)
    repeats = np.unique(data['groups'][mask])
    out.update(repeat_count=len(repeats), fold_count=len(np.unique(repeats // 100)),
               minimum_abs_speed_rad_s=float(np.min(np.abs(actual[mask]))) if mask.any() else None,
               maximum_abs_speed_rad_s=float(np.max(np.abs(actual[mask]))) if mask.any() else None,
               direction_error_rate=float(np.mean(actual[mask] * pred[mask] < 0)) if relative and mask.any() else None,
               zero_output_count=int(np.count_nonzero(pred[mask] == 0)))
    return out


def summarize(grouped):
    seed_rows = []
    for (model, subject, condition, seed), entries in grouped.items():
        base = dict(model=model, subject=subject, condition=condition, seed=seed)
        for speed in SPEEDS:
            parts = [part for label, part in entries if label == speed]
            if parts:
                data = concatenate(parts)
                seed_rows.append(dict(base, test_speed=speed, speed_bin='all', transition_margin_s=0.,
                                      **metrics(data, np.ones(len(data['time']), dtype=bool), relative=True),
                                      persistent_low_segments=None))
        if condition != 'mixed':
            continue
        data = concatenate([part for _, part in entries])
        for margin in MARGINS:
            interior = ((data['time'] >= data['start'] + margin - 1e-8)
                        & (data['time'] < data['stop'] - margin - 1e-8))
            for idx, label in enumerate(BINS):
                mask = interior & (data['bin'] == idx)
                seed_rows.append(dict(base, test_speed='pooled', speed_bin=label, transition_margin_s=margin,
                                      **metrics(data, mask, relative=idx > 0),
                                      persistent_low_segments=persistent_low_count(data, mask) if idx == 1 else None))
    keys = ('model', 'subject', 'condition', 'test_speed', 'speed_bin', 'transition_margin_s')
    partitions = defaultdict(list)
    for row in seed_rows:
        partitions[tuple(row[k] for k in keys)].append(row)
    summaries = []
    fixed = {'sample_count', 'adjacent_pair_count', 'repeat_count', 'fold_count',
             'minimum_abs_speed_rad_s', 'maximum_abs_speed_rad_s', 'persistent_low_segments'}
    for labels, rows in partitions.items():
        summary = dict(zip(keys, labels), seed_count=len(rows))
        for name in (k for k in rows[0] if k not in keys and k != 'seed'):
            values = [r[name] for r in rows]
            if name in fixed and any(v != values[0] for v in values):
                raise ValueError(f'Seeds did not share test masks: {labels}')
            summary[name] = (values[0] if name in fixed else
                             float(np.mean(values)) if all(v is not None for v in values) else None)
        summaries.append(summary)
    return seed_rows, summaries


def covered(row, metric):
    return (row[metric] is not None and row['sample_count'] >= 20
            and row['adjacent_pair_count'] >= 10 and row['repeat_count'] >= 2)


def exact_wilcoxon(delta):
    """Enumerate signs on nonzero absolute ranks, using average ranks for ties."""
    nonzero = delta[delta != 0]
    if not len(nonzero):
        return 1.
    ranks = rankdata(np.abs(nonzero), method='average')
    observed = abs(np.sign(nonzero) @ ranks)
    signs = np.asarray(list(product((-1, 1), repeat=len(ranks))))
    return float(np.mean(np.abs(signs @ ranks) >= observed - 1e-12))


def study_statistics(metrics_rows, subjects):
    index = {(r['model'], r['subject'], r['condition'], r['test_speed'],
              r['speed_bin'], r['transition_margin_s']): r for r in metrics_rows}
    effects, totals, h1 = [], [], []
    for model in MODELS:
        comparisons = defaultdict(list)
        for subject in subjects:
            def get(condition, speed, label='all', margin=0.):
                return index[model, subject, condition, speed, label, margin]
            def add(family, name, metric, left, right):
                row = dict(model=model, subject=subject, family=family, comparison=name,
                           metric=metric, left=left, right=right,
                           difference=left-right if left is not None and right is not None else None)
                effects.append(row)
                comparisons[family, name, metric].append(row)
            for speed in SPEEDS:
                single, mixed = get(speed, speed), get('mixed', speed)
                h1.append(dict(model=model, subject=subject, protocol_speed=speed,
                               sample_count=single['sample_count'], repeat_count=single['repeat_count'],
                               single_rmse=single['rmse'], mixed_rmse=mixed['rmse'],
                               delta_rmse=mixed['rmse']-single['rmse'],
                               single_nrmse=single['nrmse'], mixed_nrmse=mixed['nrmse'],
                               delta_nrmse=mixed['nrmse']-single['nrmse']))
                add('core' if speed == 'slow' else 'secondary', f'H1_{speed}_rmse', 'rmse',
                    mixed['rmse'], single['rmse'])
            for metric in ('rmse', 'nrmse'):
                slow = get('mixed', 'slow')[metric]-get('slow', 'slow')[metric]
                for speed in ('normal', 'fast'):
                    other = get('mixed', speed)[metric]-get(speed, speed)[metric]
                    add('selectivity' if metric == 'rmse' else 'selectivity_nrmse',
                        f'H1_slow_minus_{speed}_{metric}', metric, slow, other)
            for margin in MARGINS:
                low, high = (get('mixed', 'pooled', label, margin) for label in ('low', 'high'))
                for metric in H2_METRICS:
                    add('core' if margin == 0 else 'transitions',
                        f'H2_{metric}' if margin == 0 else f'H2_{metric}_margin_{margin:.1f}',
                        metric, low[metric] if covered(low, metric) else None,
                        high[metric] if covered(high, metric) else None)
        for (family, name, metric), rows in comparisons.items():
            delta = np.asarray([r['difference'] for r in rows if r['difference'] is not None])
            rng = np.random.default_rng(20261211)
            bounds = np.quantile(rng.choice(delta, (10000, len(delta))).mean(axis=1), [.025, .975]) if len(delta) else [None, None]
            sd = float(np.std(delta, ddof=1)) if len(delta) > 1 else 0.
            totals.append(dict(model=model, family=family, comparison=name, metric=metric, n_subjects=len(delta),
                               positive_subjects=int(np.count_nonzero(delta > 0)),
                               negative_subjects=int(np.count_nonzero(delta < 0)),
                               mean_difference=float(delta.mean()) if len(delta) else None,
                               median_difference=float(np.median(delta)) if len(delta) else None,
                               ci95_low=bounds[0], ci95_high=bounds[1],
                               paired_dz=float(delta.mean()/sd) if sd > 0 else None,
                               p_two_sided=exact_wilcoxon(delta) if len(delta) == 6 else None, p_holm=None,
                               excluded_subjects=','.join(r['subject'] for r in rows if r['difference'] is None)))
        for family in ('core', 'secondary', 'selectivity', 'selectivity_nrmse', 'transitions'):
            rows = [r for r in totals if r['model'] == model and r['family'] == family]
            adjusted = holm([r['p_two_sided'] if r['p_two_sided'] is not None else 1. for r in rows])
            for r, p in zip(rows, adjusted):
                if r['p_two_sided'] is not None:
                    r['p_holm'] = p
    return h1, effects, totals


def render_report(path, output, run, frozen, h1, study, rows, steps):
    def link(name):
        return '../../' + (output / name).relative_to(ROOT).as_posix()

    def f(value, digits=3):
        return '—' if value is None else f'{value:.{digits}f}'

    def direction(row):
        return f"{row['positive_subjects']}/{row['n_subjects']}"

    lookup = {(r['model'], r['comparison']): r for r in study}
    labels = ('H1：慢速 RMSE，混合减单训', 'H2：低速 − 高速 NRMSE',
              'H2：低速 − 高速相对误差波动')
    test_counts = Counter()
    raw_test_count = 0
    for fold in frozen['subjects'].values():
        for group in fold.values():
            for repeat in group['repetitions']:
                if repeat['split'] == 'test':
                    test_counts[repeat['speed']] += repeat['windows']
                    raw_test_count += 1
    text = [
        '# Elbow-EMG-IMU 第二数据集探索性评估',
        '',
        '## 评价范围',
        '',
        f'基于训练批次 {run.name} 的 360 个任务和 1,320 次拟合。'
        f'6 名受试者各做五折，每次重复只在一个测试折出现，合计 {raw_test_count} 个重复。'
        f'慢、常、快三档各有 {test_counts["slow"]:,}、{test_counts["normal"]:,}、'
        f'{test_counts["fast"]:,} 个独立于训练的测试窗口。'
        'OLS 与两种神经网络在相同的折外窗口上比较单速和混合训练。',
        '',
        '训练、验证和评价只使用标称 0.0kg 的 CH1、CH4 与候选屈曲核心段。'
        '每个 200 ms EMG 窗完整位于核心段内，步长为 20 ms。休息、保持和伸展均排除。'
        '同步偏移来自各折训练重复的活动相关，速度标签来自追加 1 Hz 低通后的候选角度。'
        '跨设备同步和近肘传感器的肢段归属仍缺少独立核验。',
        '',
        '先按人、模型、条件和种子拼合折外预测计算指标，再平均同一受试者的种子指标。'
        '误差差分只取同一折、同一重复且间隔 20 ms 的相邻点。'
        'H2 低速、高速各须达到 20 窗、10 个有效相邻对、2 个测试重复。'
        '六人可配对时枚举非零差的 Wilcoxon 符号翻转，绝对差并列使用平均秩。'
        '区间为 10,000 次受试者配对 bootstrap，种子 20261211。'
        '每个模型的三项核心比较使用 Holm 校正，H1 选择性另成检验族。',
        '',
        '## H1 与 H2 核心比较',
        '',
        '| 模型 | 比较 | 配对均值差 | 95% CI | 正向人数 | 原始 p | Holm p |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    for model, model_name in MODELS.items():
        for comparison, label in zip(CORE, labels):
            r = lookup[model, comparison]
            text.append(f'| {model_name} | {label} | {f(r["mean_difference"])} | '
                        f'[{f(r["ci95_low"])}, {f(r["ci95_high"])}] | {direction(r)} | '
                        f'{f(r["p_two_sided"], 4)} | {f(r["p_holm"], 4)} |')
    text.extend(['', '## H1 分速度损失与低速选择性', '',
                 '| 模型 | 速度 | 单速 RMSE | 混合 RMSE | 损失 RMSE | 损失 NRMSE |',
                 '|---|---|---:|---:|---:|---:|'])
    for model, name in MODELS.items():
        for speed, label in zip(SPEEDS, ('慢速', '常速', '高速')):
            selected = [r for r in h1 if r['model'] == model and r['protocol_speed'] == speed]
            values = [f(np.mean([r[key] for r in selected])) for key in
                      ('single_rmse', 'mixed_rmse', 'delta_rmse', 'delta_nrmse')]
            text.append(f'| {name} | {label} | ' + ' | '.join(values) + ' |')
    text.extend(['', 'RMSE 单位为 rad/s。损失为混合减对应单速。低速选择性直接比较损失差。', '',
                 '| 模型 | 低速−常速 RMSE 损失差 | 低速−高速 RMSE 损失差 | Holm p（两项） |',
                 '|---|---:|---:|---:|'])
    for model, name in MODELS.items():
        normal, fast = [lookup[model, f'H1_slow_minus_{speed}_rmse'] for speed in ('normal', 'fast')]
        text.append(f'| {name} | {f(normal["mean_difference"])} | {f(fast["mean_difference"])} | '
                    f'{f(normal["p_holm"], 4)} / {f(fast["p_holm"], 4)} |')
    text.extend(['', '## H2 混合模型与时间覆盖', '',
                 '| 模型 | 区间 | 窗口数 | 相邻对 | 真实速度 RMS | RMSE | NRMSE | 绝对误差波动 | 相对误差波动 |',
                 '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for model, name in MODELS.items():
        for label, title in zip(BINS, ('近静止', '低速', '中速', '高速')):
            selected = [r for r in rows if r['model'] == model and r['test_speed'] == 'pooled'
                        and r['speed_bin'] == label and r['transition_margin_s'] == 0]
            keys = ('target_rms', 'rmse', 'nrmse', 'error_difference_rms', 'relative_error_difference_rms')
            values = [[r[k] for r in selected if r[k] is not None] for k in keys]
            text.append(f'| {name} | {title} | {sum(r["sample_count"] for r in selected)} | '
                        f'{sum(r["adjacent_pair_count"] for r in selected)} | '
                        + ' | '.join(f(np.mean(v)) if v else '—' for v in values) + ' |')
    text.extend(['', '表中各项数值先在受试者内跨折聚合，再对有该指标的受试者等权平均。'
                 '低速和高速核心检验使用同时满足覆盖门槛的配对受试者。', '',
                 '| 模型 | 屈曲两端排除 | 低速−高速 NRMSE | 低速−高速相对误差波动 | 配对人数 |',
                 '|---|---:|---:|---:|---:|'])
    for model, name in MODELS.items():
        for margin in MARGINS[1:]:
            a, b = [lookup[model, f'H2_{metric}_margin_{margin:.1f}'] for metric in H2_METRICS]
            text.append(f'| {name} | {margin:.1f} s | {f(a["mean_difference"])} | '
                        f'{f(b["mean_difference"])} | {a["n_subjects"]} / {b["n_subjects"]} |')
    text.extend(['', '## 与 ULTra-MoCap 对照', '',
                 'ULTra-MoCap 角速度研究中，MLP 和 CNN-LSTM 的慢速混合训练 RMSE 损失获得统计支持，'
                 '相对低速解码困难在多模型中出现。该研究同时包含屈曲和伸展。'
                 '本报告的屈曲核心段仅能比较低速和高速，端点排除对应启动／终止敏感性。'
                 '与原研究的非换向分析及因果解释应结合各自的动作范围和标签质量。', '',
                 '## 训练诊断和数据文件', ''])
    for (model, condition), values in sorted(steps.items()):
        text.append(f'- {MODELS[model]} / {condition} 的最佳验证步数中位数为 {int(np.median(values))}，'
                    f'{sum(v == 5000 for v in values)}/{len(values)} 个种子选择了第 5,000 步。')
    text.extend(['', f'[H1 逐受试者损失]({link("h1_subject_losses.csv")}) · '
                 f'[H2 和全速度指标]({link("subject_metrics.csv")}) · '
                 f'[配对统计]({link("paired_statistics.csv")}) · '
                 f'[逐受试者配对差]({link("paired_differences.csv")}) · '
                 f'[折外预测]({link("oof_predictions.csv")}) · '
                 f'[评价清单]({link("manifest.json")})', ''])
    with path.open('x', encoding='utf-8') as stream:
        stream.write('\n'.join(text))


def evaluate(run):
    run = Path(run).resolve(strict=True)
    plan, manifest_path, frozen, tasks = preflight(run)
    output = run_path(ROOT / 'outputs/Elbow-EMG-IMU/cross_dataset/evaluation', 'exploratory')
    path = output / 'oof_predictions.csv'
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('subject', 'load', 'session', 'speed_condition', 'cycle', 'repetition',
                         'fold', 'model', 'train_condition', 'seed', 'timestamp_s', 'omega_true_rad_s',
                         'omega_pred_rad_s', 'phase', 'speed_bin'))
        grouped, steps = predict_folds(run, plan, manifest_path, frozen, tasks, writer)
    seed, summaries = summarize(grouped)
    h1, differences, tests = study_statistics(summaries, list(frozen['subjects']))
    for name, data in [('seed_metrics', seed), ('subject_metrics', summaries), ('h1_subject_losses', h1),
                       ('paired_statistics', tests), ('paired_differences', differences)]:
        write_csv(output / f'{name}.csv', data)
    report = ROOT / 'docs/report' / f'Elbow-EMG-IMU_0kg_探索性评估_{output.name.removeprefix("exploratory_")}.md'
    write_json(output / 'manifest.json', {
        'status': 'exploratory_oof_evaluation', 'source_analysis_ready': frozen['analysis_ready'],
        'training_run': str(run), 'training_plan_sha256': sha256(run / 'plan.json'),
        'task_index_sha256': sha256(run / 'tasks.jsonl'), 'fold_manifest': str(manifest_path),
        'fold_manifest_sha256': sha256(manifest_path), 'evaluation_sha256': sha256(__file__),
        'files': {name.name: sha256(name) for name in output.glob('*.csv')},
        'oof_window_predictions': sum(len(p['actual']) for group in grouped.values() for _, p in group),
        'report': str(report)})
    render_report(report, output, run, frozen, h1, tests, summaries, steps)
    return report
