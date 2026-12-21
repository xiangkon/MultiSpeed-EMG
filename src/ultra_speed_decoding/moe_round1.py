"""Run the frozen ULTra-MoCap first-round MoE comparison."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
from itertools import product
import multiprocessing as mp
import os
from pathlib import Path
import sys
import traceback

# Each spawn process owns a single training thread.
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch

from src.preprocessing.emg import sha256
from src.preprocessing.ultra_motion_ranges import load_trial
from .additional_models import _cnn, code_hashes, load_model_features, predict, validate_config
from .data import ROOT, SPEEDS, configured_path, load_features, read_json, verify_dataset, write_json
from .evaluation import speed_bin
from .moe import expert_regression, instantaneous_class, isal_b_weights, losses, make_model, state_hash
from .moe_evaluation import angle_events, response, rms, routing, score
from .training import new_run, select_pools

DEFAULT = ROOT / 'configs/ultra_speed_decoding/cnn_lstm_moe_round1.json'
MODELS = ('M0', 'M1', 'M2', 'M3', 'M4')
GUARDS = ('normal_rmse', 'fast_rmse', 'medium_rmse', 'high_rmse',
          'low_relative_error_difference_rms', 'near_stationary_rmse')
CORE = ('slow_rmse', 'normal_rmse', 'fast_rmse', 'low_rmse', 'low_nrmse', 'low_error_difference_rms',
        'low_relative_error_difference_rms', 'medium_rmse', 'high_rmse', 'near_stationary_rmse',
        'overall_rmse', 'overall_rms_ratio', 'nonturn_low_nrmse')
COUNTS = dict(M0=115457, M1=120737, M2=120774, M3=120774, M4=120774)


def csv_table(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def context(spec):
    prior = configured_path(spec['speed_loss_run'])
    manifest = read_json(prior / 'screening_manifest.json')
    status = read_json(prior / 'run_status.json')
    dataset_path = Path(manifest['dataset_manifest'])
    data = verify_dataset(dataset_path)
    base = manifest['base_td']
    validate_config(base)
    if (status['state'] != 'completed' or status['failed'] or manifest['evaluation_scope'] != 'validation_only'
            or spec['subjects'] != manifest['subjects'] or manifest['seeds'] != spec['seeds']
            or tuple(spec['models']) != MODELS or data['fingerprint'] != manifest['dataset_fingerprint']
            or sha256(dataset_path) != manifest['dataset_manifest_sha256']
            or len(data['subjects']) != 11 or {'P01', 'P05'} & set(data['subjects'])
            or base['model'] != 'cnn_lstm' or base['condition'] != 'mixed'
            or (base['training']['updates'], base['training']['batch_size'],
                base['training']['validation_interval']) != (5000, 64, 50)
            or sha256(Path(data['dataset_config_path'])) != data['source_dataset_config_sha256']):
        raise ValueError('Prior screening scope or frozen TD protocol differs')
    for subject in spec['subjects']:
        edges = data['speed_bins'][subject]
        if edges != manifest['speed_bins'][subject] or not (
            0 < edges['near_stationary_rad_s'] < edges['low_upper_rad_s'] < edges['medium_upper_rad_s']
        ):
            raise ValueError(f'Frozen speed edges differ: {subject}')
    return prior, manifest, dataset_path, data, base


def trials(dataset, data, base, subject, split):
    return {s: load_model_features(dataset, data, subject, s, split, base) for s in SPEEDS}


def flattened(trials):
    return {key: np.concatenate([trials[s][key] for s in SPEEDS]) for key in ('x', 'y', 'time')} | {
        'trial': np.repeat(SPEEDS, [len(trials[s]['y']) for s in SPEEDS])}


def scaler(train, pools):
    mean = np.mean([np.mean(train[s]['x'][pools[s]], axis=(0, 3)) for s in SPEEDS], axis=0)
    variance = np.mean([np.mean((train[s]['x'][pools[s]] - mean[None, :, :, None])**2, axis=(0, 3))
                        for s in SPEEDS], axis=0)
    return mean.ravel(), np.where(variance > 1e-20, np.sqrt(variance), 1.).ravel()


def schedule(pools, budget, seed):
    rng = np.random.default_rng(seed)
    base, remainder = divmod(budget['batch_size'], len(SPEEDS))
    checksum = hashlib.sha256()
    batches = []
    for step in range(1, budget['updates'] + 1):
        indices = []
        for i, s in enumerate(SPEEDS):
            size = base + ((i-step) % len(SPEEDS) < remainder)
            ix = rng.choice(pools[s], size=size, replace=True)
            checksum.update(np.asarray([size, *ix], dtype='<i8').tobytes())
            indices.append(ix)
        batches.append(indices)
    return batches, checksum.hexdigest()


def predict_arrays(model, features, device):
    model.eval()
    with torch.no_grad():
        outputs = [model(torch.as_tensor(x, dtype=torch.float32, device=device))
                   for x in np.array_split(features, np.arange(256, len(features), 256))]
    if isinstance(outputs[0], tuple):
        return tuple(torch.cat(field).cpu().numpy().astype(float) for field in zip(*outputs))
    return (torch.cat(outputs)[:, 0].cpu().numpy().astype(float),)


def fit(model, name, train, valid, batches, base, edges, coefficient, seed, device, *, isal_alpha=None,
        expert_coefficient=None):
    budget, network = base['training'], base['network']
    optimizer = torch.optim.Adam(model.parameters(), lr=budget['learning_rate'])

    def tensors(trials):
        return {s: tuple(torch.as_tensor(trials[s][k], dtype=torch.float32, device=device)
                         for k in ('x', 'y')) for s in SPEEDS}

    training, validation = tensors(train), tensors(valid)
    labels = {}
    if name == 'M3':
        labels = {s: torch.full((len(train[s]['y']),), i, device=device, dtype=torch.long) for i, s in enumerate(SPEEDS)}
    elif name == 'M4':
        labels = {s: torch.as_tensor(instantaneous_class(train[s]['y'], edges), device=device) for s in SPEEDS}
    if expert_coefficient is not None and (
        not labels or isal_alpha is not None or not np.isfinite(expert_coefficient) or expert_coefficient < 0
    ):
        raise ValueError('ERS requires supervised gate labels and ordinary fusion MSE')
    weight_pool = None
    if isal_alpha is not None:
        weight_pool = {s: torch.as_tensor(isal_b_weights(train[s]['y'], edges['near_stationary_rad_s'],
                                                       edges['low_upper_rad_s'], isal_alpha),
                                         dtype=training[s][1].dtype, device=device) for s in SPEEDS}
    best, history, interval, expert_interval = None, [], [], []
    for step, indices in enumerate(batches, 1):
        model.train()
        ix = {s: torch.as_tensor(a, device=device) for s, a in zip(SPEEDS, indices)}
        x, y = (torch.cat([training[s][k][ix[s]] for s in SPEEDS]) for k in range(2))
        target = torch.cat([labels[s][ix[s]] for s in SPEEDS]) if labels else None
        weights = torch.cat([weight_pool[s][ix[s]] for s in SPEEDS]) if weight_pool is not None else None
        optimizer.zero_grad(set_to_none=True)
        output = model(x)
        total, reg, gate = losses(output, y, target, network['target_scale_rad_s'], coefficient, weights)
        if expert_coefficient is not None:
            expert, counts, sums = expert_regression(output[3], y, target, network['target_scale_rad_s'])
            if expert_coefficient:
                total = total + expert_coefficient * expert
            expert_interval.append(torch.cat((expert.detach().reshape(1), counts, sums.detach(), counts == 0)))
        if not torch.isfinite(total):
            raise ValueError(f'Nonfinite loss at update {step}')
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), budget['gradient_clip'], error_if_nonfinite=True)
        optimizer.step()
        interval.append(torch.stack((total.detach(), reg.detach(), gate.detach())))
        if step % budget['validation_interval'] and step != len(batches):
            continue
        model.eval()
        with torch.no_grad():
            errors = {}
            for s, (x, y) in validation.items():
                output = model(x)
                pred = output[0] if isinstance(output, tuple) else output[:, 0]
                errors[s] = float((pred-y).square().mean().cpu())
        value = float(np.mean(list(errors.values())))
        if not np.isfinite(value):
            raise ValueError(f'Nonfinite validation MSE at update {step}')
        total_avg, reg_avg, gate_avg = torch.stack(interval).mean(dim=0).cpu().tolist()
        expert_log = {}
        if expert_interval:
            aggregate = torch.stack(expert_interval).sum(dim=0).cpu().tolist()
            expert_average = aggregate[0] / len(expert_interval)
            weighted = expert_coefficient * expert_average
            expert_log = dict(training_expert=expert_average, training_weighted_expert=weighted,
                              weighted_expert_to_reg=weighted / reg_avg if reg_avg else None)
            for k, (count, squared_error, absent) in enumerate(zip(aggregate[1:4], aggregate[4:7], aggregate[7:10])):
                expert_log.update({f'class_{k}_windows': int(count), f'class_{k}_missing_batches': int(absent),
                                   f'expert_{k}_training_class_mse': squared_error / count if count else None})
            expert_interval.clear()
        interval.clear()
        history.append(dict(seed=seed, step=step, validation_mse_rad_s_squared=value,
                            **{f'validation_{s}_mse': errors[s] for s in SPEEDS},
                            training_total=total_avg, training_reg=reg_avg, training_gate=gate_avg,
                            training_weighted_gate=coefficient*gate_avg,
                            weighted_gate_to_reg=coefficient*gate_avg/reg_avg if reg_avg else None, **expert_log))
        if best is None or value < best['validation_mse']:
            best = dict(selected_step=step, validation_mse=value,
                        state={k: t.detach().cpu().clone() for k, t in model.state_dict().items()})
    model.load_state_dict(best['state'])
    return best, history


def archive(path, valid, bins):
    with np.load(path, allow_pickle=False) as saved:
        for field, expected in (('actual_rad_s', valid['y']), ('time_seconds', valid['time']),
                                ('trial_speed', valid['trial']), ('speed_bin', bins)):
            np.testing.assert_array_equal(saved[field], expected, err_msg=str(path))
        prediction = saved['predicted_rad_s']
    if prediction.shape != valid['y'].shape or not np.isfinite(prediction).all():
        raise ValueError(f'Invalid prediction arrays: {path}')
    return prediction


def reuse_m0(prior, manifest, base, name, subject, seed, device, valid, bins, batch_hash, initialization):
    if name != 'M0':
        return None
    if device != manifest['device'] or any(manifest['code_sha256'].get(k) != v for k, v in code_hashes().items()):
        return None
    folder = prior / 'L0' / subject / f'seed_{seed}'
    try:
        result = read_json(folder / 'result.json')
        weights = result['weights']
        checkpoint = torch.load(folder / 'model.pt', map_location='cpu', weights_only=True)
        with (folder / 'selection_history.csv').open(encoding='utf-8-sig', newline='') as stream:
            history = list(csv.DictReader(stream))
        steps = list(range(base['training']['validation_interval'], base['training']['updates'] + 1,
                           base['training']['validation_interval']))
        best = min(history, key=lambda row: float(row['validation_mse_rad_s_squared']))
        if (weights['batch_sha256'] != batch_hash or weights['initialization_sha256'] != initialization
                or checkpoint['subject'] != subject or checkpoint['seed'] != seed or checkpoint['configuration'] != 'L0'
                or checkpoint['dataset_fingerprint'] != manifest['dataset_fingerprint']
                or checkpoint['network'] != base['network'] or checkpoint['completed_updates'] != base['training']['updates']
                or [int(row['step']) for row in history] != steps
                or int(best['step']) != checkpoint['selected_step']
                or float(best['validation_mse_rad_s_squared']) != checkpoint['validation_mse_rad_s_squared']):
            raise ValueError('Saved L0 schedule, model or selection differs')
        path = folder / 'validation_predictions.npz'
        prediction = archive(path, valid, bins)
        np.testing.assert_allclose(prediction, predict(checkpoint, valid['x']), atol=1e-5, rtol=1e-5)
        return prediction, checkpoint, history, str(folder)
    except (OSError, ValueError, KeyError, RuntimeError, AssertionError) as exc:
        print(f'{subject}/{seed} will rerun M0: {exc}', flush=True)
        return None


def responses(dataset, subject, valid, prediction):
    results = []
    for s in SPEEDS:
        scope = dataset['scope'][subject][s]
        trial = load_trial(Path(dataset['data_root']), subject, scope['trial'])
        for path in trial['paths'].values():
            key = path.relative_to(Path(dataset['data_root'])).as_posix()
            if sha256(path) != dataset['source_hashes'][key]:
                raise ValueError(f'Frozen angle source changed: {path}')
        references = angle_events(trial['time'], trial['angle'], scope['splits']['validation'], dataset['config'])
        at = valid['trial'] == s
        results.extend(dict(trial=s, **row) for row in response(valid['time'][at], valid['y'][at], prediction[at], references))
    return results


def execute_job(run, spec, data, dataset_path, prior, prior_meta, base, name, subject, seed, device, *,
                variant=None, isal_alpha=None):
    if (variant is None) != (isal_alpha is None) or (variant is not None and name != 'M4'):
        raise ValueError('The only supported regression-loss variant is M4 with ISAL-B')
    model_id = variant or name
    directory = run / 'fits' / model_id / subject / f'seed_{seed}'
    directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(base['training']['threads'])
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    train = trials(dataset_path, data, base, subject, 'train')
    validation = trials(dataset_path, data, base, subject, 'validation')
    valid = flattened(validation)
    train_flat = flattened(train)
    edges = data['speed_bins'][subject]
    bins = speed_bin(valid['y'], edges)
    pools = select_pools(train, base, seed)
    batches, batch_hash = schedule(pools, base['training'], seed)
    mean, scale = scaler(train, pools)
    model, original_hash, trunk_hash = make_model(mean, scale, base['network'], spec, name)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if parameters != COUNTS[name]:
        raise ValueError(f'{name}: expected {COUNTS[name]} parameters, got {parameters}')
    initial_hash = state_hash(model.state_dict())
    sigma = rms(train_flat['y'])
    coefficient = spec['auxiliary_factor'] * sigma**2 / base['network']['target_scale_rad_s']**2 if name in ('M3', 'M4') else 0.
    reused = reuse_m0(prior, prior_meta, base, name, subject, seed, device, valid, bins, batch_hash, original_hash)
    reuse_folder = None
    if reused:
        predicted, checkpoint, history, reuse_folder = reused
        outputs = (predicted,)
        best = dict(selected_step=checkpoint['selected_step'], validation_mse=checkpoint['validation_mse_rad_s_squared'],
                    state=checkpoint['state_dict'])
        for row in history:
            row.update(training_gate=0., training_weighted_gate=0., weighted_gate_to_reg=0.)
    else:
        model = model.to(device)
        best, history = fit(model, name, train, validation, batches, base, edges, coefficient, seed, device,
                            isal_alpha=isal_alpha)
        outputs = predict_arrays(model, valid['x'], device)
    predicted = outputs[0]
    diagnostics = {}
    points = dict(actual_rad_s=valid['y'], predicted_rad_s=predicted, time_seconds=valid['time'],
                  trial_speed=valid['trial'], speed_bin=bins,
                  instant_class=instantaneous_class(valid['y'], edges),
                  trial_class=np.array([SPEEDS.index(s) for s in valid['trial']]))
    if len(outputs) > 1:
        _, logits, gates, experts = outputs
        train_gates = predict_arrays(model, train_flat['x'], device)[2]
        diagnostics = routing(valid['y'], predicted, valid['time'], valid['trial'], bins, edges, gates, experts,
                              train_gates, train_flat['trial'], instantaneous_class(train_flat['y'], edges), name)
        points.update(logits=logits, gates=gates, experts_rad_s=experts, training_mean_gates=train_gates.mean(axis=0))
    info = dict(model=model_id, subject=subject, seed=seed, parameter_count=parameters,
                completed_updates=len(batches), selected_step=best['selected_step'], validation_mse=best['validation_mse'],
                sigma_train=sigma, lambda_gate=coefficient, lambda_gate_rad_s_squared=coefficient *
                base['network']['target_scale_rad_s']**2, batch_sha256=batch_hash,
                backbone_sha256=trunk_hash, initialization_sha256=initial_hash, reused_from=reuse_folder,
                **{k: next((r.get(k) for r in history if int(r['step']) == best['selected_step']), None)
                   for k in ('training_reg', 'training_gate', 'training_weighted_gate', 'weighted_gate_to_reg')})
    if variant is not None:
        info.update(architecture=name, regression_loss='ISAL-B', isal_alpha=isal_alpha)
    diagnostics['response'] = responses(data, subject, valid, predicted)
    files = []
    if not reused:
        checkpoint = dict(config=spec, base=base, model=model_id, subject=subject, seed=seed, target_unit='rad/s',
                          dataset_fingerprint=data['fingerprint'], state_dict=best['state'])
        if variant is not None:
            checkpoint.update(architecture=name, regression_loss='ISAL-B', isal_alpha=isal_alpha)
        torch.save(checkpoint, directory / 'model.pt')
        files.append('model.pt')
    else:
        info['reused_model_sha256'] = sha256(Path(reuse_folder) / 'model.pt')
    csv_table(directory / 'selection_history.csv', history)
    np.savez_compressed(directory / 'validation_predictions.npz', **points)
    files.extend(('selection_history.csv', 'validation_predictions.npz'))
    result = dict(fit=info, metrics=score(valid['y'], predicted, valid['time'], valid['trial'], bins),
                  diagnostics=diagnostics, files={file: sha256(directory / file) for file in files})
    write_json(directory / 'result.tmp', result)
    (directory / 'result.tmp').replace(directory / 'result.json')
    return result


def average(rows, keys, fields):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    return [{**dict(zip(keys, key)), **{f: float(np.mean(values)) if (values := [
        r[f] for r in group if r.get(f) is not None]) else None for f in fields}} for key, group in groups.items()]


def contrasts(rows, comparators, fields):
    lookup = {(row['model'], row['subject'], row['seed']): row for row in rows}
    paired = []
    for row in rows:
        model, subject, seed = (row[k] for k in ('model', 'subject', 'seed'))
        for reference in comparators:
            if model == reference:
                continue
            base = lookup[reference, subject, seed]
            paired.append(dict(model=model, reference=reference, subject=subject, seed=seed,
                               **{k: row[k] - base[k] if row[k] is not None and base[k] is not None else None
                                  for k in fields}))
    return paired


def decisions(spec, seed_rows, subjects, means):
    threshold = spec['improvement_threshold']
    base = means['M0']
    all_rows, winners = [], {}
    for name in MODELS[1:]:
        for route, metric in (('H1', 'slow_rmse'), ('H2', 'low_nrmse')):
            by_subject = {r['subject']: r[metric] for r in subjects if r['model'] == name}
            base_subject = {r['subject']: r[metric] for r in subjects if r['model'] == 'M0'}
            deltas = [by_subject[s] - base_subject[s] for s in spec['subjects']]
            positive = [-d for d in deltas if d < 0]
            seed_deltas = [float(np.mean([r[metric] for r in seed_rows if r['seed'] == seed and r['model'] == name]) -
                                 np.mean([r[metric] for r in seed_rows if r['seed'] == seed and r['model'] == 'M0']))
                           for seed in spec['seeds']]
            guard = {k: means[name][k] / base[k] - 1 for k in GUARDS}
            improvement = 1 - means[name][metric] / base[metric]
            eligible = (improvement >= threshold and len(positive) >= spec['minimum_improved']
                        and max(guard.values()) <= threshold
                        and (route != 'H2' or means[name]['low_rmse'] <= base['low_rmse']))
            better_than_wide = means[name][metric] < means['M1'][metric]
            all_rows.append(dict(model=name, route=route, improvement=improvement, improved=len(positive),
                                 eligible_m0=eligible, better_than_wide=better_than_wide if name != 'M1' else None,
                                 largest_gain_share=max(positive)/sum(positive) if positive else None,
                                 seed_0_change=seed_deltas[0], seed_1_change=seed_deltas[1],
                                 third_seed_review=min(seed_deltas) < 0 < max(seed_deltas)
                                 or bool(positive and max(positive) > .5 * sum(positive)),
                                 wide_metric_difference=means[name][metric] - means['M1'][metric], **guard))
    for route in ('H1', 'H2'):
        pool = [r for r in all_rows if r['route'] == route and r['model'] != 'M1' and r['eligible_m0']
                and r['better_than_wide']]
        if pool:
            winner = min(pool, key=lambda r: (-r['improvement'], max(r[k] for k in GUARDS[:4]),
                                              r['low_relative_error_difference_rms'], r['model']))
            winners[route] = winner['model']
    return all_rows, winners


def response_summary(records):
    summaries = []
    for identity in sorted({(r['model'], r['subject'], r['seed'], r['trial'], r['event']) for r in records}):
        rows = [r for r in records if tuple(r[k] for k in ('model', 'subject', 'seed', 'trial', 'event')) == identity]
        eligible = [r for r in rows if r['eligible']]
        matched = [r for r in eligible if r['matched']]
        timing = np.array([r['time_difference_s'] for r in matched])
        amplitude = np.array([r['amplitude_difference'] for r in matched if r['amplitude_difference'] is not None])
        summaries.append(dict(zip(('model', 'subject', 'seed', 'trial', 'event'), identity), eligible=len(eligible),
                              matched=len(matched), miss_rate=1-len(matched)/len(eligible) if eligible else None,
                              time_median_s=float(np.median(timing)) if len(timing) else None,
                              time_mae_s=float(np.abs(timing).mean()) if len(timing) else None,
                              amplitude_bias=float(amplitude.mean()) if len(amplitude) else None,
                              amplitude_mae=float(np.abs(amplitude).mean()) if len(amplitude) else None,
                              extra_crossings=sum(r['extra_crossings'] or 0 for r in eligible)))
    return summaries


def response_risks(subject_means, response_means):
    risks = []
    subjects = {(r['model'], r['subject']): r for r in subject_means}
    references = {(r['model'], r['subject'], r['trial'], r['event']): r for r in response_means}
    for (model, subject), result in subjects.items():
        if model == 'M0':
            continue
        base = subjects['M0', subject]
        for metric, threshold in (('overall_rms_ratio', .05), ('overall_direction_error', .05)):
            new, old = result[metric], base[metric]
            if new is None or old is None:
                continue
            if (metric.endswith('ratio') and old-new > threshold and new < .95
                    or metric.endswith('error') and new-old > threshold):
                risks.append(dict(model=model, subject=subject, measure=metric, m0=old, candidate=new))
        for speed, event in product(SPEEDS, ('peak', 'turn')):
            baseline = references.get(('M0', subject, speed, event), {})
            candidate = references.get((model, subject, speed, event), {})
            old, new = baseline.get('time_mae_s'), candidate.get('time_mae_s')
            if old is not None and new is not None and new-old > .02+1e-8:
                risks.append(dict(model=model, subject=subject, measure=f'{speed}_{event}_time_mae_s', m0=old, candidate=new))
    return risks


def historical_reference(spec, data, dataset_path, prior, prior_meta, base):
    baseline = read_json(Path(prior_meta['baseline']))
    result, response_rows = [], []
    for subject in spec['subjects']:
        valid = flattened(trials(dataset_path, data, base, subject, 'validation'))
        bins = speed_bin(valid['y'], data['speed_bins'][subject])
        angle_reference = {s: valid['trial'] == s for s in SPEEDS}
        for name, seed in product(spec['reference_configs'], spec['seeds']):
            predicted = archive(prior / name / subject / f'seed_{seed}' / 'validation_predictions.npz', valid, bins)
            result.append(dict(model=name, subject=subject, seed=seed,
                               **score(valid['y'], predicted, valid['time'], valid['trial'], bins)))
            response_rows.extend(dict(model=name, subject=subject, seed=seed, **row)
                                 for row in responses(data, subject, valid, predicted))
        job = baseline['jobs'].get(f'{subject}/slow')
        if not job:
            raise ValueError(f'Historical TD-Slow job missing for {subject}')
        file = Path(job['run']) / 'model.pt'
        slow = angle_reference['slow']
        try:
            if sha256(file) != job['model_sha256']:
                raise ValueError('Historical TD-Slow checkpoint hash differs')
            models = torch.load(file, map_location='cpu', weights_only=True)['models']
            values = {model['seed']: rms(valid['y'][slow] - predict(model, valid['x'][slow])) for model in models}
            historical_five = float(np.mean(list(values.values()))) if len(values) == 5 else None
            paired = [values.get(seed) for seed in spec['seeds']]
        except (OSError, ValueError, RuntimeError) as exc:
            print(f'Historical TD-Slow unavailable ({subject}): {exc}', flush=True)
            historical_five, paired = None, [None] * len(spec['seeds'])
        for seed, value in zip(spec['seeds'], paired):
            result.append(dict(model='TD-Slow', subject=subject, seed=seed, slow_rmse=value,
                               five_seed_slow_rmse=historical_five))
    return result, response_rows


def table(headers, entries):
    return ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join('---' for _ in headers) + ' |',
            *['| ' + ' | '.join(map(str, row)) + ' |' for row in entries], '']


def write_report(path, spec, summaries, picks, winners, fits, diagnostic, risks):
    def number(x):
        return '—' if x is None else f'{x:.4f}'

    def percent(x):
        return '—' if x is None else f'{x:+.2%}'

    configs = (*MODELS, *spec['reference_configs'])
    header = ('配置', 'Slow RMSE', 'Normal RMSE', 'Fast RMSE', '低速 RMSE', '低速 NRMSE', '低速绝对 Jₑ',
              '低速相对 Jₑ', '中速 RMSE', '高速 RMSE', '近静止 RMSE', '总体 RMSE', '幅值 RMS 比', '非换向低速 NRMSE')
    lines = ['# MoE 第一轮实验评估报告', '', '## 范围与候选', '',
             f"冻结验证段，受试者 {'、'.join(spec['subjects'])}，种子 0、1。"
             f"已汇总 {len(fits)} 次拟合，其中复用 M0 {sum(bool(r['reused_from']) for r in fits)} 次。"
             '每次 5,000 步，先逐人平均种子，再对受试者等权平均。', '',
             '慢速整试次和瞬时低速分别对应 H1、H2。RMSE 与绝对 Jₑ 的单位为 rad/s。', '']
    for route in ('H1', 'H2'):
        winner = winners.get(route)
        row = next((r for r in picks if r['model'] == winner and r['route'] == route), None)
        if row:
            lines.append(f"- {route} 候选为 **{winner}**，相对 M0 改善 {percent(row['improvement'])}，"
                         f"{row['improved']}/6 人改善，相对 M1 的配对均值差为 {number(row['wide_metric_difference'])}。"
                         + ('第三个原有种子需复核。' if row['third_seed_review'] else ''))
        else:
            lines.append(f'- {route} 没有同时满足验证护栏和容量对照要求的 MoE 候选。')
    lines.extend(['', '## 回归性能和历史对照', '',
                  'TD-Slow 的历史五种子参考为 0.9792 rad/s。'
                  f"可核验的种子 0、1 参考均值为 {number(summaries['TD-Slow']['slow_rmse'])} rad/s。", ''])
    lines.extend(table(header, [(m, *(number(summaries[m][k]) for k in CORE)) for m in configs]))
    lines.extend(table(('MoE', 'Slow RMSE − 五种子 TD-Slow（rad/s）', 'Slow RMSE − 配对种子 TD-Slow（rad/s）'),
                       [(m, number(summaries[m]['slow_rmse']-.979238766094037),
                         number(summaries[m]['slow_rmse']-summaries['TD-Slow']['slow_rmse'])
                         if summaries['TD-Slow']['slow_rmse'] is not None else '—') for m in MODELS]))
    lines.extend(['## 筛选与容量对照', '',
                  'H1 以 Slow RMSE 筛选。H2 以瞬时低速 NRMSE 筛选，并要求低速 RMSE 不升。'
                  '两条路线均要求至少改善 5%、至少四人改善，且六项性能护栏各自的增幅不超过 5%。', ''])
    lines.extend(table(('配置', '路线', '相对 M0 改善', '改善人数', 'M0 达标', '主指标 − M1',
                        '种子 0 / 1 配对差', '最大中高速 RMSE 增幅', '低速相对 Jₑ 变化', '近静止 RMSE 变化'),
                       [(r['model'], r['route'], percent(r['improvement']), r['improved'], '是' if r['eligible_m0'] else '否',
                         number(r['wide_metric_difference']), f"{number(r['seed_0_change'])} / {number(r['seed_1_change'])}",
                         percent(max(r[k] for k in GUARDS[:4])), percent(r[GUARDS[4]]), percent(r[GUARDS[5]])) for r in picks]))
    lines.extend(['## 门控机制', '',
                  '同一模型的推理干预使用相同验证窗口。固定平均门控取自训练窗口。', ''])
    lines.extend(table(('监督模型', 'Slow RMSE − M2', '低速 NRMSE − M2', '低速相对 Jₑ − M2'),
                       [(m, *(number(summaries[m][k] - summaries['M2'][k]) for k in
                              ('slow_rmse', 'low_nrmse', 'low_relative_error_difference_rms')))
                        for m in ('M3', 'M4')]))
    lines.extend(table(('配置', '推理方式', 'Slow RMSE', '低速 NRMSE', '低速相对 Jₑ', '中速 RMSE', '高速 RMSE', '总体 RMSE'),
                       [(r['model'], r['mode'], *(number(r[k]) for k in (
                           'slow_rmse', 'low_nrmse', 'low_relative_error_difference_rms',
                           'medium_rmse', 'high_rmse', 'overall_rmse'))) for r in diagnostic['interventions']]))
    lines.extend(table(('配置', '辅助分类 balanced accuracy', 'Macro-F1'),
                       [(r['model'], number(r['balanced_accuracy']), number(r['macro_f1']))
                        for r in diagnostic['classification'] if r['scope'] == 'overall']))
    gate_lookup = {(r['model'], r['grouping'], r['group'], r['expert']): r['weight'] for r in diagnostic['gates']}
    lines.extend(table(('配置', '分组', '数据组', '专家 0', '专家 1', '专家 2'),
                       [(m, grouping, group, *(number(gate_lookup.get((m, grouping, group, e))) for e in range(3)))
                        for m in ('M2', 'M3', 'M4')
                        for grouping, groups in (('trial_train_aligned' if m == 'M2' else 'trial', SPEEDS),
                                                 ('instant_train_aligned' if m == 'M2' else 'instant_gate', ('0', '1', '2')))
                        for group in groups]))
    lines.extend(['M2 的试次与瞬时门控矩阵分别按训练段对齐后汇总。专家干预表中的 M2 单专家行保留原编号，'
                  '反映各模型同编号输出的汇总。', ''])
    lines.extend(table(('配置', '速度或运动组', '专家输出变化 RMS', '门控变化 RMS', '输出变化误差 RMS'),
                       [(r['model'], r['group'], number(r['a_rms']), number(r['b_rms']), number(r['change_error_rms']))
                        for r in diagnostic['gate_change'] if r['group'] in ('low', 'high', 'turn')]))
    lines.extend(['## 响应与幅值风险', '',
                  '逐周期峰值和换向事件沿冻结运动周期匹配。时序风险阈值为平均绝对时序误差增加超过 20 ms。'
                  '幅值风险阈值为 RMS 比下降超过 0.05 且低于 0.95，方向风险阈值为错误率增加超过 5 个百分点。', ''])
    lines.extend(table(('配置', '试次', '事件', '时间差中位数（s）', '时序 MAE（s）', '幅值 MAE（rad/s）', '漏检率'),
                       [(r['model'], r['trial'], r['event'], number(r['time_median_s']), number(r['time_mae_s']),
                         number(r['amplitude_mae']), percent(r['miss_rate'])) for r in diagnostic['response']]))
    lines.extend(table(('配置', '受试者', '提示', 'M0', '候选'),
                       [(r['model'], r['subject'], r['measure'], number(r['m0']), number(r['candidate'])) for r in risks]
                       or [('—', '—', '无触发项目', '—', '—')]))
    lines.extend(['## 后续确认', '',
                  '第一轮以冻结验证段筛选，后续确认用 11 人、5 个种子的冻结测试段，单列本轮暂留的五人。'
                  '需要区分辅助分类对共享表征的影响和动态专家融合的贡献时，使用同一分类头和交叉熵权重的单回归头 MTL 对照。', ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    document = '\n'.join(lines)
    if path.exists():
        if path.read_text(encoding='utf-8') != document:
            raise FileExistsError(f'Report already exists with different content: {path}')
    else:
        with path.open('x', encoding='utf-8') as stream:
            stream.write(document)


def summarize(run, spec, data, dataset_path, prior, prior_meta, base, results):
    fits = [r['fit'] for r in results]
    for s, seed in product(spec['subjects'], spec['seeds']):
        group = {r['model']: r for r in fits if (r['subject'], r['seed']) == (s, seed)}
        if (len(group) != len(MODELS) or any(len({r[key] for r in group.values()}) != 1
                                             for key in ('batch_sha256', 'backbone_sha256'))
                or len({group[m]['initialization_sha256'] for m in ('M2', 'M3', 'M4')}) != 1):
            raise ValueError(f'Pairing failed for {s}/{seed}')
    identifiers = ('model', 'subject', 'seed')
    rows = [{**{k: r['fit'][k] for k in identifiers}, **r['metrics']} for r in results]
    reference, reference_response = historical_reference(spec, data, dataset_path, prior, prior_meta, base)
    fields = list(results[0]['metrics'])
    for row in rows + reference:
        row.update({k: None for k in fields if k not in row})
    subject_means = average(rows + reference, ('model', 'subject'), fields)
    overall = average(subject_means, ('model',), fields)
    means = {r['model']: r for r in overall}
    picks, winners = decisions(spec, rows, subject_means, means)
    for key, values in (('fit_summary', fits), ('performance_per_seed', rows + reference),
                        ('performance_subject', subject_means), ('performance_summary', overall),
                        ('screening_decisions', picks),
                        ('paired_differences', contrasts(rows + reference, ('M0', 'M1', 'M2', *spec['reference_configs']), fields))):
        csv_table(run / f'{key}.csv', values)
    diagnostic = {}
    groupings = {'interventions': ('model', 'mode'), 'classification': ('model', 'scope'),
                 'gate_change': ('model', 'group'), 'gates': ('model', 'grouping', 'group', 'expert')}
    for name in ('gates', 'classification', 'interventions', 'similarity', 'gate_change', 'expert_usage', 'response'):
        details = [{**{k: r['fit'][k] for k in identifiers}, **entry}
                   for r in results for entry in r['diagnostics'].get(name, [])]
        if name == 'response':
            details.extend(reference_response)
        csv_table(run / f'{name}_diagnostics.csv', details)
        if name in groupings:
            grouping = groupings[name]
            fields = [k for k in details[0] if k not in (*identifiers, *grouping)]
            diagnostic[name] = average(average(details, (*grouping, 'subject'), fields), grouping, fields)
        if name == 'response':
            summary = response_summary(details)
            csv_table(run / 'response_summary.csv', summary)
            response_subjects = average(summary, ('model', 'subject', 'trial', 'event'), [
                'eligible', 'matched', 'miss_rate', 'time_median_s', 'time_mae_s', 'amplitude_bias',
                'amplitude_mae', 'extra_crossings'])
            csv_table(run / 'response_subject.csv', response_subjects)
            diagnostic['response'] = average(response_subjects, ('model', 'trial', 'event'), [
                'time_median_s', 'time_mae_s', 'amplitude_mae', 'miss_rate'])
    risks = response_risks(subject_means, response_subjects)
    csv_table(run / 'risk_flags.csv', risks)
    report = ROOT / 'docs/report/moe' / run.name / spec['report_name']
    write_report(report, spec, means, picks, winners, fits, diagnostic, risks)
    return report, winners


def smoke(spec, data, dataset, prior, prior_meta, base, device):
    subject = spec['subjects'][0]
    seed = spec['seeds'][0]
    train = trials(dataset, data, base, subject, 'train')
    validation = trials(dataset, data, base, subject, 'validation')
    valid = flattened(validation)
    edges = data['speed_bins'][subject]
    bins = speed_bin(valid['y'], edges)
    full_pools = select_pools(train, base, seed)
    _, batch_hash = schedule(full_pools, base['training'], seed)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    _, original, _ = make_model(*scaler(train, full_pools), base['network'], spec, 'M0')
    reusable = reuse_m0(prior, prior_meta, base, 'M0', subject, seed, prior_meta['device'], valid, bins, batch_hash, original)
    if reusable is None:
        print('M0 artifact did not pass reuse checks. Formal GPU jobs can refit M0.', flush=True)
    tiny = {**base, 'training': {**base['training'], 'updates': 2, 'validation_interval': 2}}
    batches, _ = schedule(full_pools, tiny['training'], seed)
    vc, vm = edges['low_upper_rad_s'], edges['medium_upper_rad_s']
    np.testing.assert_array_equal(instantaneous_class(np.array([-vm, -vc, 0, vc, vm, vm+1]), edges),
                                  [1, 0, 0, 0, 1, 2])
    original_fit, _ = _cnn(train, validation, full_pools, tiny, seed, device)
    initial_moe = None
    flat_train = flattened(train)
    for name in MODELS:
        torch.manual_seed(seed)
        model, _, _ = make_model(*scaler(train, full_pools), base['network'], spec, name)
        assert sum(p.numel() for p in model.parameters()) == COUNTS[name]
        model = model.to(device)
        if name in ('M2', 'M3', 'M4'):
            model.eval()
            x = torch.as_tensor(valid['x'][:8], dtype=torch.float32, device=device)
            y = torch.as_tensor(valid['y'][:8], dtype=torch.float32, device=device)
            prediction, logits, gates, experts = model(x)
            assert prediction.shape == y.shape and logits.shape == gates.shape == experts.shape == (8, 3)
            torch.testing.assert_close(gates.sum(dim=1), torch.ones(8, device=device))
            torch.testing.assert_close(prediction, (gates*experts).sum(dim=1), rtol=1e-5, atol=1e-6)
            if initial_moe is None:
                initial_moe = prediction.detach()
            torch.testing.assert_close(prediction, initial_moe, rtol=0, atol=0)
            params = [list(expert.parameters())[0] for expert in model.experts]
            assert len({p.data_ptr() for p in params}) == 3
            assert not torch.equal(params[0], params[1])
            if name == 'M3':
                target = torch.arange(8, device=device) % 3
                reg = losses((prediction, logits, gates, experts), y, target, 1., .1)[1]
                reg.backward(retain_graph=True)
                assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                           for p in [*params, model.gate[0].weight, model.encoder.conv1.weight])
                model.zero_grad(set_to_none=True)
                torch.nn.functional.cross_entropy(logits, target).backward()
                assert all(p.grad is None for p in params)
                assert all(p.grad is not None and p.grad.abs().sum() > 0
                           for p in [model.gate[0].weight, model.encoder.conv1.weight])
        coefficient = .1 if name in ('M3', 'M4') else 0.
        best, _ = fit(model, name, train, validation, batches, tiny, edges, coefficient, seed, device)
        output = predict_arrays(model, valid['x'], device)
        if name == 'M0':
            for key in original_fit['state_dict']:
                torch.testing.assert_close(best['state'][key], original_fit['state_dict'][key], rtol=0, atol=0)
        if len(output) > 1:
            training_gate = predict_arrays(model, flat_train['x'], device)[2]
            routing(valid['y'], output[0], valid['time'], valid['trial'], bins, edges, output[2], output[3],
                    training_gate, flat_train['trial'], instantaneous_class(flat_train['y'], edges), name)
        response_rows = responses(data, subject, valid, output[0])
        if not any(r['eligible'] for r in response_rows if r['event'] == 'peak'):
            raise ValueError('No eligible frozen validation half-cycle')
    print(f'Five models passed two-update checks on {device}; historical M0 match: {reusable is not None}.', flush=True)


def load_result(run, name, subject, seed):
    directory = run / 'fits' / name / subject / f'seed_{seed}'
    path = directory / 'result.json'
    if not path.exists():
        return None
    result = read_json(path)
    fit = result['fit']
    if (fit['model'], fit['subject'], fit['seed']) != (name, subject, seed):
        raise ValueError(f'Invalid saved fit identity: {path}')
    if any(sha256(directory / name) != digest for name, digest in result['files'].items()):
        raise ValueError(f'Saved fit files changed: {path}')
    if fit['reused_from'] and sha256(Path(fit['reused_from']) / 'model.pt') != fit['reused_model_sha256']:
        raise ValueError(f'Reused M0 checkpoint changed: {path}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT)
    parser.add_argument('--device', choices=('cpu', 'cuda'))
    parser.add_argument('--workers', type=int)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--check', action='store_true', help='Run five two-update checks without a formal run')
    args = parser.parse_args()
    spec = read_json(args.config)
    device = args.device or spec['device']
    workers = args.workers if args.workers is not None else spec['workers']
    if workers < 1:
        parser.error('Workers must be positive')
    if device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    if args.check and args.resume:
        parser.error('--check and --resume cannot be combined')
    prior, prior_meta, dataset_path, data, base = context(spec)
    if args.check:
        smoke(spec, data, dataset_path, prior, prior_meta, base, device)
        return
    own_files = ['moe.py', 'moe_round1.py', 'moe_evaluation.py', 'evaluation.py', 'low_speed_analysis.py']
    calibration = {}
    for subject in spec['subjects']:
        labels = np.concatenate([load_features(dataset_path, data, subject, s, 'train')['y'] for s in SPEEDS])
        sigma = rms(labels)
        lambda_physical = spec['auxiliary_factor'] * sigma**2
        calibration[subject] = dict(sigma_train=sigma, lambda_gate_rad_s_squared=lambda_physical,
                                    lambda_gate_optimizer=lambda_physical / base['network']['target_scale_rad_s']**2)
    frozen = dict(config=spec, base=base, device=device, dataset_path=str(dataset_path), fingerprint=data['fingerprint'],
                  dataset_manifest_sha256=sha256(dataset_path), prior_screening_sha256=sha256(prior/'screening_manifest.json'),
                  config_sha256=sha256(args.config), evaluation_scope='validation_only',
                  speed_edges={s: data['speed_bins'][s] for s in spec['subjects']},
                  gate_calibration=calibration,
                  split_scope={s: data['scope'][s] for s in spec['subjects']}, parameter_counts=COUNTS,
                  versions=dict(torch=str(torch.__version__), numpy=np.__version__, python=sys.version),
                  code={**code_hashes(), **{f: sha256(Path(__file__).with_name(f)) for f in own_files}},
                  guardrails=list(GUARDS))
    if args.resume:
        run = args.resume.resolve()
        previous = read_json(run / 'moe_screening_manifest.json')
        if {k: v for k, v in previous.items() if k != 'initial_workers'} != frozen:
            raise ValueError('Resume requires the same config, device, data and code')
        status_path = run / 'run_status.json'
        if status_path.exists() and read_json(status_path)['state'] == 'completed':
            print(f'Already completed: {run}', flush=True)
            return
    else:
        run = new_run(configured_path(spec['output_root']), spec['version'])
        write_json(run / 'moe_screening_manifest.json', {**frozen, 'initial_workers': workers})
    jobs = list(product(MODELS, spec['subjects'], spec['seeds']))
    results = {job: value for job in jobs if (value := load_result(run, *job)) is not None}
    pending = [job for job in jobs if job not in results]
    failures = []
    status_path = run / 'run_status.json'
    prior_failures = read_json(status_path).get('failure_history', []) if status_path.exists() else []
    status = dict(state='running', total=len(jobs), completed=len(results), workers=workers,
                  failure_history=prior_failures)
    write_json(status_path, status)
    print(f'MoE output: {run}; {len(pending)} pending fits on {device}, {workers} workers', flush=True)
    try:
        if pending:
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as executor:
                futures = {executor.submit(execute_job, run, spec, data, dataset_path, prior, prior_meta, base,
                                           *job, device): job for job in pending}
                for future in as_completed(futures):
                    job = futures[future]
                    try:
                        results[job] = future.result()
                    except Exception as exc:
                        failure = dict(model=job[0], subject=job[1], seed=job[2], error=str(exc),
                                       traceback=''.join(traceback.format_exception(exc)))
                        failures.append(failure)
                        print(f'Failed {job}: {exc}', file=sys.stderr, flush=True)
                    else:
                        print(f'{len(results)}/{len(jobs)} {job}', flush=True)
                    status.update(completed=len(results), failure_history=prior_failures + failures)
                    write_json(status_path, status)
        if failures:
            raise RuntimeError(f'{len(failures)} fits failed. Resume this run to retry incomplete jobs.')
        report, winners = summarize(run, spec, data, dataset_path, prior, prior_meta, base, [results[job] for job in jobs])
        status.update(state='completed', report=str(report), winners=winners)
        print(f'MoE report: {report}', flush=True)
    except BaseException as exc:
        status.update(state='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        write_json(status_path, status)


if __name__ == '__main__':
    main()
