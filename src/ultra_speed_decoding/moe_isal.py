"""First paired validation comparison of M4 with ISAL-B regression."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import multiprocessing as mp
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback

from . import moe_round1 as round1
from .data import ROOT, configured_path, read_json, write_json
from .evaluation import speed_bin
from .moe import isal_b_weights, losses
from .moe_evaluation import score
from .training import new_run
from src.preprocessing.emg import sha256

np, torch = round1.np, round1.torch
DEFAULT = ROOT / 'configs/ultra_speed_decoding/cnn_lstm_m4_l4.json'
GUARDS = round1.GUARDS
PRIMARY = ('slow_rmse', 'low_nrmse', 'low_rmse', 'low_relative_error_difference_rms')
FIELDS = tuple(dict.fromkeys((
    *PRIMARY, *GUARDS, 'low_error_difference_rms', 'overall_rmse', 'equal_trial_rmse',
    'overall_rms_ratio', 'low_rms_ratio', 'high_rms_ratio', 'overall_direction_error',
    'nonturn_low_nrmse', 'nonturn_low_relative_error_difference_rms',
)))


def context(config):
    if (config['architecture'], config['regression_loss'], config['loss_reference_id'], config['alpha']) != (
        'M4', 'ISAL-B', 'L4-A2', 2
    ):
        raise ValueError('This experiment specifies only M4 with the frozen L4-A2 regression loss')
    moe_run = configured_path(config['moe_reference_run'])
    frozen = read_json(moe_run / 'moe_screening_manifest.json')
    status = read_json(moe_run / 'run_status.json')
    spec = frozen['config']
    prior, prior_meta, dataset, data, base = round1.context(spec)
    loss = prior_meta['candidate_losses'][config['loss_reference_id']]
    if (status['state'] != 'completed' or status['completed'] != status['total'] or status['total'] != 60
            or frozen['fingerprint'] != data['fingerprint'] or frozen['evaluation_scope'] != 'validation_only'
            or frozen['base'] != base or frozen['device'] != prior_meta['device']
            or loss != {'family': 'L4', 'alpha': config['alpha'], 'p': 2}):
        raise ValueError('The archived MoE and ISAL runs do not match this paired comparison')
    return moe_run, frozen, prior, prior_meta, dataset, data, base, spec


def prior_rows(config, inputs):
    moe_run, frozen, prior, _, dataset, data, base, spec = inputs
    references = {}
    for s in spec['subjects']:
        valid = round1.flattened(round1.trials(dataset, data, base, s, 'validation'))
        edges = data['speed_bins'][s]
        bins = speed_bin(valid['y'], edges)
        for seed in spec['seeds']:
            m4 = round1.load_result(moe_run, 'M4', s, seed)
            m0 = round1.load_result(moe_run, 'M0', s, seed)
            if m0 is None or m4 is None:
                raise FileNotFoundError(f'Archived M0 or M4 missing for {s}/{seed}')
            directory = prior / config['loss_reference_id'] / s / f'seed_{seed}'
            loss_path = directory / 'validation_predictions.npz'
            l4 = read_json(directory / 'result.json')
            fit, base_fit = m4['fit'], m0['fit']
            if (base_fit['batch_sha256'] != fit['batch_sha256'] or l4['weights']['batch_sha256'] != fit['batch_sha256']
                    or base_fit['backbone_sha256'] != fit['backbone_sha256']
                    or fit['completed_updates'] != base['training']['updates']
                    or l4['metrics']['config'] != config['loss_reference_id'] or l4['metrics']['seed'] != seed
                    or l4['metrics']['subject'] != s or l4['weights']['v0'] != edges['near_stationary_rad_s']
                    or l4['weights']['vc'] != edges['low_upper_rad_s']
                    or frozen['speed_edges'][s] != edges):
                raise ValueError(f'Archived pairing or speed threshold mismatch: {s}/{seed}')
            paths = {
                'M0': moe_run / 'fits' / 'M0' / s / f'seed_{seed}' / 'validation_predictions.npz',
                'M4': moe_run / 'fits' / 'M4' / s / f'seed_{seed}' / 'validation_predictions.npz',
                config['loss_reference_id']: loss_path,
            }
            metrics = {}
            for name, path in paths.items():
                prediction = round1.archive(path, valid, bins)
                metrics[name] = score(valid['y'], prediction, valid['time'], valid['trial'], bins)
                if name != config['loss_reference_id']:
                    original = m0['metrics'] if name == 'M0' else m4['metrics']
                    keys = {k: k for k in FIELDS}
                else:
                    original = l4['metrics']
                    keys = {k: k for k in PRIMARY[:3]} | {'low_relative_error_difference_rms': 'low_relative_je'}
                for key, original_key in keys.items():
                    found = metrics[name][key]
                    expected = original[original_key]
                    if found is None or expected is None:
                        if found != expected:
                            raise ValueError(f'Validation metric availability differs: {path} {key}')
                    else:
                        np.testing.assert_allclose(found, expected, rtol=1e-10, atol=1e-10, err_msg=str(path))
            references[s, seed] = dict(fit=fit, metrics=metrics,
                                       archives={name: {'path': str(path), 'sha256': sha256(path)}
                                                 for name, path in paths.items()})
    return references


def run_fit(run, config, inputs, subject, seed, device, base=None):
    _, _, prior, prior_meta, dataset, data, original, spec = inputs
    return round1.execute_job(run, spec, data, dataset, prior, prior_meta, base or original,
                              config['architecture'], subject, seed, device, variant=config['model_id'],
                              isal_alpha=config['alpha'])


def verify_pair(fit, reference):
    for field in ('batch_sha256', 'backbone_sha256', 'initialization_sha256', 'lambda_gate', 'sigma_train',
                  'completed_updates', 'parameter_count'):
        if fit[field] != reference[field]:
            raise ValueError(f"Paired M4 design differs for {fit['subject']}/{fit['seed']}: {field}")


def check(config, inputs, device):
    _, _, _, _, dataset, data, base, spec = inputs
    references = prior_rows(config, inputs)
    subject, seed = spec['subjects'][0], spec['seeds'][0]
    edges = data['speed_bins'][subject]
    v0, vc = edges['near_stationary_rad_s'], edges['low_upper_rad_s']
    sizes = np.array([-2*vc, -v0, 0, v0, 2*vc])
    weights = isal_b_weights(sizes, v0, vc, config['alpha'])
    np.testing.assert_array_equal(weights, weights[::-1])
    assert weights[2] == 1 and weights[1] > 1
    prediction = torch.arange(3, dtype=torch.float64).reshape(3, 1).requires_grad_()
    target = torch.zeros(3, dtype=torch.float64)
    plain = losses(prediction, target, None, 2., 0.)[1]
    same = losses(prediction, target, None, 2., 0., torch.ones_like(target))[1]
    torch.testing.assert_close(plain, same)
    torch.testing.assert_close(torch.autograd.grad(plain, prediction, retain_graph=True)[0],
                               torch.autograd.grad(same, prediction)[0])
    tiny = {**base, 'training': {**base['training'], 'updates': 2, 'validation_interval': 2}}
    with TemporaryDirectory(prefix='m4_l4_check_') as folder:
        root = Path(folder)
        result = run_fit(root, config, inputs, subject, seed, device, tiny)
        assert round1.load_result(root, config['model_id'], subject, seed)['fit']['selected_step'] == 2
        reference = references[subject, seed]['fit']
        for field in ('initialization_sha256', 'lambda_gate', 'sigma_train'):
            assert result['fit'][field] == reference[field]
        assert result['fit']['training_gate'] > 0 and result['fit']['training_reg'] > 0
        assert result['diagnostics']['interventions']
    print(f'ISAL-B checks, 36 historical prediction alignments, and two updates on {device} passed.', flush=True)


def evaluate(run, config, spec, references, results):
    model = config['model_id']
    l4 = config['loss_reference_id']
    controls = ('M0', 'M4', l4)
    pair_rows, contrasts, interactions, fits, event_rows, routing_rows = [], [], [], [], [], []
    for key, result in results.items():
        subject, seed = key
        archived = references[key]
        fit = result['fit']
        verify_pair(fit, archived['fit'])
        fits.append(fit)
        scores = {**archived['metrics'], model: result['metrics']}
        pair_rows.extend(dict(model=name, subject=subject, seed=seed, **{f: scores[name][f] for f in FIELDS})
                         for name in (*controls, model))
        for control in controls:
            differences = {f: scores[model][f] - scores[control][f]
                           if scores[model][f] is not None and scores[control][f] is not None else None for f in FIELDS}
            contrasts.append(dict(reference=control, subject=subject, seed=seed, **differences))
        interactions.append(dict(subject=subject, seed=seed, **{
            f: scores[model][f] - scores['M4'][f] - scores[l4][f] + scores['M0'][f]
            for f in PRIMARY}))
        event_rows.extend(dict(model=model, subject=subject, seed=seed, **r)
                          for r in result['diagnostics']['response'])
        for name in ('gates', 'classification', 'interventions', 'similarity', 'gate_change', 'expert_usage'):
            routing_rows.extend(dict(diagnostic=name, subject=subject, seed=seed, **r)
                                for r in result['diagnostics'][name])
    per_subject = round1.average(pair_rows, ('model', 'subject'), FIELDS)
    overall = {r['model']: r for r in round1.average(per_subject, ('model',), FIELDS)}
    paired_subjects = round1.average(contrasts, ('reference', 'subject'), FIELDS)
    average_interaction = round1.average(round1.average(interactions, ('subject',), PRIMARY), (), PRIMARY)[0]
    guard_changes = {f: overall[model][f] / overall['M0'][f] - 1 for f in GUARDS}
    guard_pass = max(guard_changes.values()) <= spec['improvement_threshold']
    decisions = {}
    for route, primary in (('H1', 'slow_rmse'), ('H2', 'low_nrmse')):
        delta = {name: [r[primary] for r in paired_subjects if r['reference'] == name] for name in controls}
        change = 1 - overall[model][primary] / overall['M0'][primary]
        count = sum(x < 0 for x in delta['M0'])
        decisions[route] = dict(improvement=change, improved_subjects=count,
                                guard_pass=guard_pass, meets_m0_gate=(
                                    guard_pass and change >= spec['improvement_threshold']
                                    and count >= spec['minimum_improved']
                                    and (route != 'H2' or overall[model]['low_rmse'] <= overall['M0']['low_rmse'])),
                                beats_both_standalone=all(overall[model][primary] < overall[m][primary] for m in ('M4', l4)),
                                better_than_m4=sum(x < 0 for x in delta['M4']),
                                better_than_l4=sum(x < 0 for x in delta[l4]),
                                seed_mean_differences={name: {str(seed): float(np.mean([
                                    r[primary] for r in contrasts if r['reference'] == name and r['seed'] == seed]))
                                    for seed in spec['seeds']} for name in controls})
    for name, rows in (('fit_summary', fits), ('performance_per_seed', pair_rows),
                       ('performance_by_subject', per_subject), ('performance_summary', list(overall.values())),
                       ('paired_differences', contrasts), ('factorial_interaction', interactions),
                       ('routing_diagnostics', routing_rows), ('response_diagnostics', event_rows)):
        round1.csv_table(run / f'{name}.csv', rows)
    write_json(run / 'screening_decisions.json', {'routes': decisions, 'guard_changes': guard_changes,
                                                 'mean_interaction': average_interaction})
    return overall, paired_subjects, average_interaction, decisions, guard_changes


def report(path, config, spec, results, comparison):
    means, pairs, interaction, decisions, guards = comparison
    model, l4 = config['model_id'], config['loss_reference_id']

    def value(number):
        return '—' if number is None else f'{number:.4f}'

    lines = ['# M4 + L4-A2 组合实验报告', '', '## 设计与口径', '',
             f"使用冻结验证段，受试者 {'、'.join(spec['subjects'])}，种子 0、1。"
             f"新增 {len(results)} 次组合模型拟合，每次 5,000 步。M0、M4 和 L4-A2 复用相同验证窗口上的历史预测。",
             '', '组合沿用 M4 的三专家瞬时门控、训练批次和 CE 系数。回归项使用 L4-A2，'
             '按真实训练速度计算 ISAL-B 权重并在批内归一化，加权 MSE 沿用原输出尺度。'
             '按三试次等权的原始验证 MSE 选更新步。各指标先按人平均种子，再按人等权汇总。',
             '', '## 主性能', '']
    fields = ('slow_rmse', 'normal_rmse', 'fast_rmse', 'low_rmse', 'low_nrmse', 'low_relative_error_difference_rms',
              'medium_rmse', 'high_rmse', 'near_stationary_rmse', 'overall_rmse', 'overall_rms_ratio',
              'nonturn_low_nrmse')
    lines.extend(round1.table(('配置', 'Slow RMSE', 'Normal RMSE', 'Fast RMSE', '低速 RMSE', '低速 NRMSE',
                              '低速相对 Jₑ', '中速 RMSE', '高速 RMSE', '近静止 RMSE', '总体 RMSE',
                              '预测/真实 RMS 比', '非换向低速 NRMSE'),
                             [(name, *(value(means[name][f]) for f in fields)) for name in ('M0', 'M4', l4, model)]))
    lines.extend(['RMSE 的单位为 rad/s。共用护栏按组合相对 M0 的百分比变化计算，正数为误差上升。', ''])
    lines.extend(round1.table(('Normal', 'Fast', '中速', '高速', '低速相对 Jₑ', '近静止'),
                             [[f'{guards[f]:+.2%}' for f in GUARDS]]))
    lines.extend(['## 组合收益', ''])
    for route in ('H1', 'H2'):
        row = decisions[route]
        lines.append(f"- **{route}** 相对 M0 改善 {row['improvement']:+.2%}，{row['improved_subjects']}/6 人改善，"
                     f"{'达到' if row['meets_m0_gate'] else '未达到'}上一轮工程筛选标准。"
                     f"优于 M4 和 L4-A2 的人数分别为 {row['better_than_m4']}/6 和 {row['better_than_l4']}/6；"
                     f"{'受试者等权均值优于两项单独方案。' if row['beats_both_standalone'] else '受试者等权均值未同时优于两项单独方案。'}")
    lines.extend(['', '差中之差定义为组合 − M4 − L4-A2 + M0。负数表示该误差指标在描述性加性参照下额外降低。'
                  '该对比基于 6 人验证段，供筛选和比较使用。', ''])
    lines.extend(round1.table(('指标', '组合 − M4', '组合 − L4-A2', '差中之差'),
                             [(label, value(means[model][f] - means['M4'][f]),
                               value(means[model][f] - means[l4][f]), value(interaction[f]))
                              for label, f in zip(('Slow RMSE', '低速 NRMSE', '低速 RMSE', '低速相对 Jₑ'), PRIMARY)]))
    lines.extend(['## 逐人配对差', '', '两种子平均，差值为组合减对照。负值表示组合误差更低。', ''])
    lines.extend(round1.table(('对照', '受试者', 'Slow RMSE', '低速 NRMSE', '低速 RMSE', '低速相对 Jₑ'),
                             [(r['reference'], r['subject'], *(value(r[f]) for f in PRIMARY)) for r in pairs]))
    lines.extend(['## 种子一致性', '', '各数字为相应种子的受试者等权平均差值，按组合减对照计算。', ''])
    lines.extend(round1.table(('路线', '对照', '种子 0', '种子 1'),
                             [(route, name, value(changes['0']), value(changes['1']))
                              for route, decision in decisions.items()
                              for name, changes in decision['seed_mean_differences'].items()]))
    path.parent.mkdir(parents=True, exist_ok=True)
    document = '\n'.join(lines)
    if path.exists():
        if path.read_text(encoding='utf-8') != document:
            raise FileExistsError(f'Report already exists with different content: {path}')
    else:
        with path.open('x', encoding='utf-8') as stream:
            stream.write(document)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT)
    parser.add_argument('--device', choices=('cuda', 'cpu'))
    parser.add_argument('--workers', type=int)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    config = read_json(args.config)
    device = args.device or config['device']
    worker_count = config['workers'] if args.workers is None else args.workers
    if not 1 <= worker_count <= 12 or (args.check and args.resume):
        parser.error('Use 1–12 workers and choose either --check or --resume')
    if device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    inputs = context(config)
    moe_run, moe_frozen, prior, _, dataset, data, base, spec = inputs
    if args.check:
        check(config, inputs, device)
        return
    if device != moe_frozen['device']:
        parser.error(f"Formal paired comparison uses {moe_frozen['device']}; --check may use either device")
    references = prior_rows(config, inputs)
    torch_code = ('moe.py', 'moe_round1.py', 'moe_evaluation.py', 'moe_isal.py', 'evaluation.py', 'low_speed_analysis.py')
    frozen = dict(config=config, base=base, subjects=spec['subjects'], seeds=spec['seeds'],
                  evaluation_scope='validation_only', device=device, data_fingerprint=data['fingerprint'],
                  dataset_manifest_sha256=sha256(dataset), config_sha256=sha256(args.config),
                  moe_manifest_sha256=sha256(moe_run / 'moe_screening_manifest.json'),
                  loss_manifest_sha256=sha256(prior / 'screening_manifest.json'),
                  speed_thresholds={s: data['speed_bins'][s] for s in spec['subjects']},
                  comparison_rules=dict(threshold=spec['improvement_threshold'], minimum_improved=spec['minimum_improved'],
                                        guards=list(GUARDS)),
                  pairing={f'{s}/{i}': references[s, i]['fit'] for s, i in references},
                  reference_archives={f'{s}/{i}': references[s, i]['archives'] for s, i in references},
                  versions=dict(torch=str(torch.__version__), numpy=np.__version__, python=sys.version),
                  code={**round1.code_hashes(), **{f: sha256(Path(__file__).with_name(f)) for f in torch_code}})
    if args.resume:
        run = args.resume.resolve()
        if read_json(run / 'screening_manifest.json') != frozen:
            raise ValueError('Resume requires the same config, software, data and reference predictions')
        if read_json(run / 'run_status.json')['state'] == 'completed':
            print(f'Already completed: {run}')
            return
    else:
        run = new_run(configured_path(config['output_root']), config['method_version'])
        write_json(run / 'screening_manifest.json', frozen)
    model = config['model_id']
    results = {}
    pending = []
    for key in product(spec['subjects'], spec['seeds']):
        result = round1.load_result(run, model, *key)
        if result is None:
            pending.append(key)
        else:
            verify_pair(result['fit'], references[key]['fit'])
            results[key] = result
    status_path = run / 'run_status.json'
    prior_status = read_json(status_path) if status_path.exists() else {}
    failures = []
    status = dict(state='running', workers=worker_count, total=len(references), completed=len(results),
                  failure_history=prior_status.get('failure_history', []))
    write_json(status_path, status)
    print(f'{model}: {len(pending)} pending on {device}, up to {worker_count} concurrent fits. {run}', flush=True)
    try:
        if pending:
            with ProcessPoolExecutor(max_workers=worker_count, mp_context=mp.get_context('spawn')) as pool:
                futures = {pool.submit(run_fit, run, config, inputs, *key, device): key for key in pending}
                for future in as_completed(futures):
                    key = futures[future]
                    try:
                        result = future.result()
                        verify_pair(result['fit'], references[key]['fit'])
                        results[key] = result
                        status['completed'] = len(results)
                        print(f'{len(results)}/{len(references)} {key[0]}/{key[1]}', flush=True)
                    except Exception as exc:
                        failures.append(dict(subject=key[0], seed=key[1], error=str(exc),
                                             traceback=''.join(traceback.format_exception(exc))))
                        print(f'Failed {key[0]}/{key[1]}: {exc}', file=sys.stderr, flush=True)
                    status['failure_history'] = prior_status.get('failure_history', []) + failures
                    write_json(status_path, status)
        if failures:
            raise RuntimeError(f'{len(failures)} fits failed. Resume to retry incomplete fits.')
        results = {key: results[key] for key in references}
        comparison = evaluate(run, config, spec, references, results)
        report_path = configured_path(config['report_root']) / run.name / config['report_name']
        report(report_path, config, spec, results, comparison)
        status.update(state='completed', report=str(report_path), decisions=comparison[3])
        print(f'Report: {report_path}', flush=True)
    except BaseException as exc:
        status.update(state='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        write_json(status_path, status)


if __name__ == '__main__':
    main()
