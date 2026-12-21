"""Train ten directly initialized component models on paired SS-RawSAT schedules."""

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.ultra_speed_decoding.data import ROOT
from src.ultra_speed_decoding.raw_sat import build_raw_sat
from src.ultra_speed_decoding.raw_sat_study import (
    CONFIG, SPEEDS, baseline_context, cache_training, configured_path, held_out,
    locate_archived_fit, read_json, sha256, train_job, write_csv, write_json,
)
from src.ultra_speed_decoding.temporal_components import CANDIDATES


def validation_scores(folder):
    result = read_json(folder/'result.json')
    with (folder/'training.csv').open(encoding='utf-8-sig', newline='') as stream:
        row = next(r for r in csv.DictReader(stream) if int(r['step']) == result['selected_step'])
    return np.sqrt([float(row[f'validation_{speed}_mse']) for speed in SPEEDS])


def train_all(run, cache, spec, base, configs, baseline_jobs, subjects, workers):
    planned = list(product(spec['candidates'], subjects, spec['conditions'], spec['seeds']))
    options = dict(variance_floor_uv2=base['variance_floor_uv2'], mse_reference=base['mse_reference'],
                   trial_loss=dict(name='scale_normalized_mse', **base['trial_losses']['scale_normalized_mse']))
    pending = []
    for variant, subject, condition, seed in planned:
        folder = run/variant/'fits'/subject/condition/f'seed_{seed}'
        if (folder/'result.json').exists():
            result = read_json(folder/'result.json')
            if not all(sha256(folder/name) == digest for name, digest in result['files'].items()):
                raise ValueError(f'Checkpoint digest mismatch in {folder}')
        else:
            pending.append((variant, subject, condition, seed))
    completed = len(planned) - len(pending)
    print(f'Verified {completed}/{len(planned)} completed fits', flush=True)
    # Recycle worker processes between waves to release CUDA graph allocator pools.
    for start in range(0, len(pending), 8*workers):
        with ProcessPoolExecutor(max_workers=workers) as executor:
            tasks = {}
            for variant, subject, condition, seed in pending[start:start+8*workers]:
                job = (subject, condition, seed)
                future = executor.submit(train_job, run/variant, cache/f'{subject}.npz', job,
                                         dict(options, ablation=variant), configs[condition],
                                         baseline_jobs[f'{subject}/{condition}'])
                tasks[future] = variant
            for future in as_completed(tasks):
                job, result = future.result()
                completed += 1
                print(f'{completed}/{len(planned)}', tasks[future], *job,
                      f"{result['seconds']:.1f}s", flush=True)


def validation_ranking(run, spec, subjects, reference, reference_manifest):
    reference_scores = []
    for person, seed in product(subjects, spec['seeds']):
        part = Path('fits')/person/'mixed'/f'seed_{seed}'
        source = locate_archived_fit(reference, reference_manifest, part)
        reference_scores.append(validation_scores(source/part))
    reference_mean = np.mean(reference_scores, axis=0)
    ranking = []
    for variant in spec['candidates']:
        values = [validation_scores(run/variant/'fits'/p/'mixed'/f'seed_{s}')
                  for p, s in product(subjects, spec['seeds'])]
        mean = np.mean(values, axis=0)
        ratios = mean/reference_mean
        result = read_json(run/variant/'fits'/subjects[0]/'mixed'/f"seed_{spec['seeds'][0]}"/'result.json')
        ranking.append(dict(candidate=variant, parameters=result['parameters'],
                            validation_ratio=float(np.mean(ratios)),
                            **{f'validation_{s}_rmse':float(v) for s, v in zip(SPEEDS, mean)},
                            **{f'validation_{s}_ratio':float(v) for s, v in zip(SPEEDS, ratios)}))
    return sorted(ranking, key=lambda r:(r['validation_ratio'], r['parameters']))


def matrix(folder):
    with (folder/'h1_performance_matrices.csv').open(encoding='utf-8-sig', newline='') as stream:
        return {(r['condition'], r['test_speed']):r for r in csv.DictReader(stream)}


def subject_rmse(folder):
    with (folder/'subject_seed_means.csv').open(encoding='utf-8-sig', newline='') as stream:
        return {(r['subject'], r['condition'], r['test_speed']):float(r['rmse'])
                for r in csv.DictReader(stream) if r['speed_bin'] == 'all'}


def summarize(run, spec, subjects, reference, ranking):
    base = matrix(reference)
    ref_subjects = subject_rmse(reference)
    rows, paired = [], []
    for selected in ranking:
        variant = selected['candidate']
        values = matrix(run/variant)
        slow = float(values['slow','slow']['rmse'])
        mixed = [float(values['mixed',s]['rmse']) for s in SPEEDS]
        rows.append(dict(**selected, slow_single_rmse=slow, slow_increase_pct=100*(mixed[0]/slow-1),
                         **{f'mixed_{s}_rmse':v for s,v in zip(SPEEDS,mixed)},
                         **{f'mixed_{s}_r2':float(values['mixed',s]['r2']) for s in SPEEDS}))
        individual = subject_rmse(run/variant)
        for speed in SPEEDS:
            differences = np.array([individual[p,'mixed',speed]-ref_subjects[p,'mixed',speed] for p in subjects])
            interval = np.quantile(np.random.default_rng(20261219).choice(
                differences, (10000, len(subjects))).mean(axis=1), [0.025,0.975])
            paired.append(dict(candidate=variant, speed=speed, mean_rmse_difference=float(differences.mean()),
                               ci_low=float(interval[0]), ci_high=float(interval[1]),
                               improved_subjects=int(np.sum(differences<0)), subjects=len(subjects)))
    write_csv(run/'summary.csv', rows)
    write_csv(run/'paired_differences.csv', paired)
    path = ROOT/'docs/report'/f'SS-RawSAT十种直接训练架构比较_{run.name}.md'
    lines = [
        '# SS-RawSAT 十种直接训练架构比较', '',
        '十种候选均为随机初始化、端到端训练的单网络。共同使用双肌肉分流卷积、核长 3 的单尺度融合卷积、20 个时间位置、64 维特征和 64→32→1 回归头。时序模块使用两个自定义块；局部卷积块的核长为 5，扩张率依次为 1、2。', '',
        '每个块将时间混合与逐位置通道变换分开。固定时间混合使用逐通道共享的 20→20 线性映射。普通通道变换为 64→128→64 GELU MLP；门控变换用两组 128 维投影作乘性门控，再映射至 64 维。固定读出学习 20 个 softmax 时间权重。动态读出使用 16 维加性评分与位置偏置，末端查询由末位置特征产生，摘要查询为全局可学习向量。', '',
        '| 候选 | 时间混合 | 通道变换 | 特殊设置 | 读出 |',
        '|---|---|---|---|---|',
        '| c01_channel | 无 | MLP | 位置编码、归一化、残差 | 固定权重 |',
        '| c02_fixed | 固定线性 | MLP | 位置编码、归一化、残差 | 固定权重 |',
        '| c03_fixed_no_position | 固定线性 | MLP | 移除可学习位置编码 | 固定权重 |',
        '| c04_fixed_no_norm | 固定线性 | MLP | 移除块内及回归头归一化 | 固定权重 |',
        '| c05_fixed_no_residual | 固定线性 | MLP | 移除块内残差 | 固定权重 |',
        '| c06_convolution | 逐通道局部卷积 | MLP | 位置编码、归一化、残差 | 固定权重 |',
        '| c07_gated_convolution | 逐通道局部卷积 | 门控 MLP | 位置编码、归一化、残差 | 固定权重 |',
        '| c08_terminal_attention | 逐通道局部卷积 | 门控 MLP | 位置编码、归一化、残差 | 末端查询加性注意力 |',
        '| c09_summary_attention | 逐通道局部卷积 | 门控 MLP | 位置编码、归一化、残差 | 摘要查询加性注意力 |',
        '| c10_attention_no_channel | 逐通道局部卷积 | 无 | 位置编码、归一化、残差 | 末端查询加性注意力 |', '',
        '沿用 ULTra-MoCap 已冻结的整周期划分与训练协议，纳入 11 人，排除 P01、P05。每候选分别训练 Slow 单训和三速混训，种子 0–4，共 1,100 次拟合，每次 5,000 步。混训采用尺度归一化 MSE，α=0.5；单训采用 MSE。标准化和损失权重只使用训练池，训练批次索引与归档逐次核对。每次按训练速度等权的物理验证 MSE 选权。', '',
        '先平均每个种子与受试者的最佳验证检查点 RMSE，再分别除以同口径 SS-RawSAT 三速验证均值，三个比值等权平均形成验证排序。全部候选训练完成后冻结排序，再评价全部候选的测试周期。该测试集已用于第一阶段及此前架构探索，本轮结果属于同一冻结测试集上的探索性比较。', '',
        f"按验证指标选定 **{ranking[0]['candidate']}**。下表按验证排序列出，RMSE 单位为 rad/s。先对每名受试者的五种子指标取均值，再对受试者等权汇总。Slow 增幅使用各架构自己的单训结果作分母。", '',
        '| 模型 | 参数量 | 验证比值 | Slow 单训 | 混合 Slow | 混合 Normal | 混合 Fast | Slow 增幅 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    bslow = float(base['slow','slow']['rmse'])
    bmixed = [float(base['mixed',s]['rmse']) for s in SPEEDS]
    lines.append(f'| SS-RawSAT | 109,137 | 1.0000 | {bslow:.3f} | {bmixed[0]:.3f} | {bmixed[1]:.3f} | {bmixed[2]:.3f} | {100*(bmixed[0]/bslow-1):+.2f}% |')
    for row in rows:
        lines.append(f"| {row['candidate']} | {row['parameters']:,} | {row['validation_ratio']:.4f} | {row['slow_single_rmse']:.3f} | {row['mixed_slow_rmse']:.3f} | {row['mixed_normal_rmse']:.3f} | {row['mixed_fast_rmse']:.3f} | {row['slow_increase_pct']:+.2f}% |")
    lines += ['', '逐人配对差存入运行目录 paired_differences.csv。差值为候选减 SS-RawSAT，负值表示改善。区间采用受试者配对 bootstrap 10,000 次、种子 20261219，属于逐项 95% 区间。不同机制组合之间的参数量有所不同，组合结果同时受机制与容量影响。', '',
              f'[运行清单](../../{run.relative_to(ROOT).as_posix()}/manifest.json) · [汇总表](../../{run.relative_to(ROOT).as_posix()}/summary.csv) · [模型定义](../../src/ultra_speed_decoding/temporal_components.py) · [训练入口](../../scripts/ultra_speed_component_candidates.py)', '']
    path.write_text('\n'.join(lines), encoding='utf-8')
    return path


def main(run_id, workers, check):
    config = CONFIG.with_name('temporal_components_ten.json')
    spec = read_json(config)
    assert spec['candidates'] == list(CANDIDATES) and len(CANDIDATES) == 10
    base_config = CONFIG.with_name(spec['reference_config'])
    base = read_json(base_config)
    baseline = configured_path(base['baseline_study'])
    dataset, data, configs = baseline_context(baseline)
    original = read_json(baseline)
    reference = configured_path(spec['reference_run'])
    ref_manifest = read_json(reference/'manifest.json')
    assert ref_manifest['status'] == 'evaluated' and ref_manifest['subjects'] == data['subjects']
    assert ref_manifest['identity']['dataset_sha256'] == sha256(dataset)
    assert spec['seeds'] == ref_manifest['seeds'] == base['seeds']
    assert all(configs[c] == ref_manifest['training_configs'][c] for c in spec['conditions'])
    code = [Path(__file__), ROOT/'src/ultra_speed_decoding/temporal_components.py',
            ROOT/'src/ultra_speed_decoding/raw_sat.py', ROOT/'src/ultra_speed_decoding/raw_sat_study.py',
            ROOT/'src/ultra_speed_decoding/trial_losses.py', config, base_config]
    identity = dict(config=spec, candidate_components=CANDIDATES, dataset_sha256=sha256(dataset),
                    baseline_sha256=sha256(baseline), reference_manifest_sha256=sha256(reference/'manifest.json'),
                    code={p.relative_to(ROOT).as_posix():sha256(p) for p in code})
    run = configured_path(spec['output_root'])/run_id
    manifest_file = run/'manifest.json'
    if manifest_file.exists():
        manifest = read_json(manifest_file)
        if manifest['identity'] != identity:
            raise ValueError('Run identity differs; use a new run directory')
        if manifest['status'] == 'evaluated':
            print('Already evaluated', run, flush=True)
            return
    else:
        manifest = dict(identity=identity, subjects=data['subjects'], seeds=spec['seeds'],
                        conditions=spec['conditions'], training_configs={c:configs[c] for c in spec['conditions']},
                        dataset_manifest=str(dataset), status='training', planned_fits=1100,
                        workers=workers, torch=str(torch.__version__), device=torch.cuda.get_device_name(),
                        selection=spec['selection'])
    with TemporaryDirectory(prefix='ultra_component_candidates_') as directory:
        cache = Path(directory)
        cache_training(cache, dataset, data)
        if check:
            options = dict(variance_floor_uv2=base['variance_floor_uv2'], trial_loss=dict(
                name='scale_normalized_mse', **base['trial_losses']['scale_normalized_mse']))
            for variant in spec['candidates']:
                person = data['subjects'][0]
                _, result = train_job(cache/variant, cache/f'{person}.npz', (person,'mixed',0),
                                      dict(options, ablation=variant), configs['mixed'],
                                      original['jobs'][f'{person}/mixed'], steps=55)
                assert np.isfinite(result['validation_mse_rad_s_squared'])
                print('Smoke passed', variant, result['parameters'], flush=True)
            return
        run.mkdir(parents=True, exist_ok=True)
        write_json(manifest_file, manifest)
        train_all(run, cache, spec, base, configs, original['jobs'], data['subjects'], workers)
    ranking = validation_ranking(run, spec, data['subjects'], reference, ref_manifest)
    write_csv(run/'validation_ranking.csv', ranking)
    manifest.update(status='evaluating', validation_selection=ranking[0]['candidate'], validation_ranking=ranking)
    write_json(manifest_file, manifest)
    print('Validation selection frozen', ranking[0], flush=True)
    for variant in spec['candidates']:
        held_out(run/variant, dataset, data, spec['conditions'], spec['seeds'],
                 model_label=variant, ablation=variant)
        print('Evaluated', variant, flush=True)
    report = summarize(run, spec, data['subjects'], reference, ranking)
    manifest.update(status='evaluated', report=report.relative_to(ROOT).as_posix(),
                    files={p.name:sha256(p) for p in run.iterdir() if p.is_file() and p != manifest_file})
    write_json(manifest_file, manifest)
    print('Completed', report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=3)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in ('', '.', '..'):
        parser.error('run_id must be a directory name')
    main(args.run_id, args.workers, args.check)
