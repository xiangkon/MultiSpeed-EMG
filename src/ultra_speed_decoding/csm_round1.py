"""Train C0–C5 and export frozen validation predictions for later evaluation."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from itertools import product
import multiprocessing as mp
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback

from . import moe_round1 as td
from .additional_models import _cnn
from .csm import SpeedMapping, angular_prediction, calibration, make_csm, objective, speed_targets
from .data import ROOT, SPEEDS, configured_path, load_features, read_json, write_json
from .evaluation import speed_bin
from .training import new_run, select_pools
from src.preprocessing.emg import sha256

np, torch = td.np, td.torch
DEFAULT = ROOT / 'configs/ultra_speed_decoding/cnn_lstm_csm_round1.json'
MODES = ('C0', 'C1', 'C2', 'C3', 'C4', 'C5')


def context(spec):
    moe = configured_path(spec['moe_reference_run'])
    source = read_json(moe / 'moe_screening_manifest.json')
    controls = source['config']
    prior, loss_manifest, dataset, data, base = td.context(controls)
    # A missing MoE fit does not prevent matching the original loss-round baseline.
    if (tuple(spec['models']) != MODES or source['fingerprint'] != data['fingerprint']
            or source['base'] != base or source['evaluation_scope'] != 'validation_only'
            or source['dataset_manifest_sha256'] != sha256(dataset)
            or spec['subjects'] != controls['subjects'] or spec['seeds'] != controls['seeds']):
        raise ValueError('CSM scope differs from the frozen reference study')
    expected = (5898, 1644, 1364)
    totals = np.zeros(3, dtype=int)
    statistics = {}
    for subject in spec['subjects']:
        edges = data['speed_bins'][subject]
        if source['speed_edges'][subject] != edges:
            raise ValueError(f'Frozen speed thresholds differ: {subject}')
        train = {s: load_features(dataset, data, subject, s, 'train') for s in SPEEDS}
        statistics[subject] = calibration(train, spec['auxiliary_factor'], base['network']['target_scale_rad_s'])
        for speed in SPEEDS:
            valid = load_features(dataset, data, subject, speed, 'validation')
            low = speed_bin(valid['y'], edges) == 1
            pairs = low[:-1] & low[1:] & np.isclose(np.diff(valid['time']), .02, rtol=0, atol=1e-8)
            totals += [len(low), int(low.sum()), int(pairs.sum())]
    if tuple(totals) != expected:
        raise ValueError(f'Validation window coverage changed: expected {expected}, found {tuple(totals)}')
    return moe, prior, loss_manifest, dataset, data, base, statistics


def setup(spec, base, name, train, seed, steps=None):
    torch.set_num_threads(base['training']['threads'])
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    pools = select_pools(train, base, seed)
    schedule, batch_hash = td.schedule(pools, base['training'], seed)
    model, hashes = make_csm(*td.scaler(train, pools), base['network'], spec, name)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if parameters != spec['models'][name]['parameters']:
        raise ValueError(f'Unexpected parameter count for {name}: {parameters}')
    if steps is not None:
        schedule = schedule[:steps]
    return model, schedule, dict(parameter_count=parameters, batch_sha256=batch_hash, **hashes)


def tensors(trials, targets, device):
    return {s: (torch.as_tensor(trials[s]['x'], dtype=torch.float32, device=device),
                torch.as_tensor(trials[s]['y'], dtype=torch.float32, device=device),
                torch.as_tensor(targets[s], dtype=torch.float32, device=device) if targets is not None else None)
            for s in SPEEDS}


def batch(trials, indices, device):
    ix = [torch.as_tensor(a, device=device) for a in indices]
    return tuple(torch.cat([trials[s][k][a] for a, s in zip(ix, SPEEDS)])
                 if trials[SPEEDS[0]][k] is not None else None for k in range(3))


def evaluation_mse(model, validation):
    model.eval()
    with torch.no_grad():
        errors = {s: float((angular_prediction(model(x)) - y).square().mean().cpu())
                  for s, (x, y, _) in validation.items()}
    score = float(np.mean(list(errors.values())))
    if not np.isfinite(score):
        raise ValueError('Nonfinite validation selection MSE')
    return score, errors


def fixed_batch(training, seed, size, device):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 24681]))
    q, r = divmod(size, len(SPEEDS))
    indices = [rng.choice(len(training[s][1]), size=q+(i < r), replace=len(training[s][1]) < q+(i < r))
               for i, s in enumerate(SPEEDS)]
    return batch(training, indices, device), {s: ix.tolist() for s, ix in zip(SPEEDS, indices)}


def gradient_diagnostics(model, observation, coefficient, target_scale, step, checkpoint):
    old_mode = model.training
    shared = model.encoder if isinstance(model, SpeedMapping) else model
    trunk = [p for part in (shared.conv1, shared.conv2, shared.lstm) for p in part.parameters()]
    speed = list(model.speed_encoder.parameters()) if isinstance(model, SpeedMapping) else []
    model.eval()
    # cuDNN recurrent backward needs this flag. The recurrent layer has no internal Dropout,
    # and the separate TD Dropout remains in evaluation mode.
    shared.lstm.train()
    try:
        x, y, target = observation
        _, main, auxiliary = objective(model(x), y, target_scale, target, coefficient)
        params = trunk + speed
        primary = torch.autograd.grad(main, params, retain_graph=bool(speed), allow_unused=True)
        weighted = torch.autograd.grad(coefficient*auxiliary, params, allow_unused=True) if speed else (None,)*len(params)
        rows = []
        for group, section in (('backbone', slice(0, len(trunk))), ('speed_encoder', slice(len(trunk), None))):
            if not params[section]:
                continue
            norm = lambda grad: float(sum(g.detach().double().square().sum().item()
                                          for g in grad if g is not None)**.5)
            a, b = norm(primary[section]), norm(weighted[section])
            if not np.isfinite([a, b]).all():
                raise ValueError(f'Nonfinite diagnostic gradient at {step}')
            rows.append(dict(step=step, checkpoint=checkpoint, parameter_group=group, primary_gradient_l2=a,
                             weighted_speed_gradient_l2=b, gradient_ratio=b/a if a else None))
        return rows
    finally:
        model.train(old_mode)


def fit(model, batches, training, validation, budget, target_scale, coefficient, seed, diagnostic_steps, observation, device):
    optimizer = torch.optim.Adam(model.parameters(), lr=budget['learning_rate'])
    best, history, gradients, interval = None, [], [], []
    for step, indices in enumerate(batches, 1):
        model.train()
        x, y, target = batch(training, indices, device)
        optimizer.zero_grad(set_to_none=True)
        total, primary, speed = objective(model(x), y, target_scale, target, coefficient)
        if not torch.isfinite(total):
            raise ValueError(f'Nonfinite objective at update {step}')
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), budget['gradient_clip'], error_if_nonfinite=True)
        optimizer.step()
        interval.append(torch.stack((total.detach(), primary.detach(), speed.detach())))
        if step in diagnostic_steps:
            gradients.extend(gradient_diagnostics(model, observation, coefficient, target_scale, step, 'scheduled'))
        if step % budget['validation_interval'] and step != len(batches):
            continue
        selection, errors = evaluation_mse(model, validation)
        total_avg, primary_avg, speed_avg = torch.stack(interval).mean(dim=0).cpu().tolist()
        interval.clear()
        history.append(dict(seed=seed, step=step, training_total_optimizer=total_avg,
                            training_reg_optimizer=primary_avg, training_reg_rad_s_squared=primary_avg*target_scale**2,
                            training_speed_mse=speed_avg, training_weighted_speed=coefficient*speed_avg,
                            weighted_speed_to_reg=coefficient*speed_avg/primary_avg if primary_avg else None,
                            validation_mse_rad_s_squared=selection,
                            **{f'validation_{s}_mse': errors[s] for s in SPEEDS}))
        if best is None or selection < best['validation_mse']:
            best = dict(selected_step=step, validation_mse=selection,
                        state={k: t.detach().cpu().clone() for k,t in model.state_dict().items()})
    model.load_state_dict(best['state'])
    gradients.extend(gradient_diagnostics(model, observation, coefficient, target_scale, best['selected_step'], 'best'))
    return best, history, gradients


def export(model, validation, bins, target, device, historical_prediction=None):
    model.eval()
    flat = td.flattened(validation)
    output = dict(time_seconds=flat['time'], actual_rad_s=flat['y'], speed_bin=bins, trial_speed=flat['trial'],
                  window_index=np.concatenate([np.arange(len(validation[s]['y'])) for s in SPEEDS]))
    if historical_prediction is not None:
        return {**output, 'predicted_rad_s': historical_prediction}
    cols = {}
    with torch.no_grad():
        for chunk in np.array_split(flat['x'], np.arange(256, len(flat['x']), 256)):
            result = model(torch.as_tensor(chunk, dtype=torch.float32, device=device))
            values = {'predicted_rad_s': angular_prediction(result)}
            if isinstance(result, dict):
                values.update({name: result[name] for name in ('z', 'u', 'gamma', 'beta', 'u_mod')})
                values['film_delta_rad_s'] = torch.nn.functional.linear(result['u_mod']-result['u'],
                                                                        model.output.weight)[:, 0] * model.target_scale
            for name, tensor in values.items():
                cols.setdefault(name, []).append(tensor.cpu().numpy())
    output.update({k: np.concatenate(v) for k,v in cols.items()})
    if target is not None:
        output['z_target'] = np.concatenate([target[s] for s in SPEEDS])
    if not all(np.isfinite(output[k]).all() for k in cols):
        raise ValueError('Nonfinite output during validation prediction export')
    return output


def save_job(run, spec, base, dataset, data, prior, prior_manifest, stats, name, subject, seed, device, *, check=False):
    directory = run / 'fits' / name / subject / f'seed_{seed}'
    directory.mkdir(parents=True, exist_ok=True)
    train = td.trials(dataset, data, base, subject, 'train')
    valid = td.trials(dataset, data, base, subject, 'validation')
    mode = spec['models'][name]['speed_target']
    training_targets = speed_targets(mode, train, stats) if mode else None
    valid_targets = speed_targets(mode, valid, stats) if mode else None
    model, batches, hashes = setup(spec, base, name, train, seed, steps=2 if check else None)
    flat = td.flattened(valid)
    bins = speed_bin(flat['y'], data['speed_bins'][subject])
    reused = td.reuse_m0(prior, prior_manifest, base, 'M0', subject, seed, device, flat, bins,
                         hashes['batch_sha256'], hashes['td_initialization_sha256']) if name == 'C0' and not check else None
    model = model.to(device)
    training, validation = tensors(train, training_targets, device), tensors(valid, valid_targets, device)
    observation, observation_indices = fixed_batch(training, seed, base['training']['batch_size'], device)
    target_scale = base['network']['target_scale_rad_s']
    coefficient = stats['lambda_optimizer'] if mode else 0.
    reused_from = None
    if reused is None:
        budget = {**base['training'], 'validation_interval': 2} if check else base['training']
        best, history, gradients = fit(model, batches, training, validation, budget, target_scale, coefficient,
                                       seed, [2] if check else spec['gradient_steps'], observation, device)
    else:
        predicted, saved, history, reused_from = reused
        best = dict(selected_step=saved['selected_step'], validation_mse=saved['validation_mse_rad_s_squared'],
                    state=saved['state_dict'])
        model.load_state_dict(best['state'])
        gradients = gradient_diagnostics(model, observation, coefficient, target_scale, best['selected_step'], 'best')
    arrays = export(model, valid, bins, valid_targets, device, predicted if reused_from else None)
    if mode:
        train_features = td.flattened(train)['x']
        model.eval()
        with torch.no_grad():
            z = [model(torch.as_tensor(x, dtype=torch.float32, device=device))['z'].cpu().numpy()
                 for x in np.array_split(train_features, np.arange(256, len(train_features), 256))]
        arrays['training_mean_z'] = np.array(np.concatenate(z).mean(dtype=np.float64))
        if not np.isfinite(arrays['training_mean_z']):
            raise ValueError('Nonfinite training mean speed condition')
        arrays['output_weight_rad_s'] = (model.output.weight*model.target_scale).detach().cpu().numpy()
    np.savez_compressed(directory / 'validation_predictions.npz', **arrays)
    selected = next(row for row in history if int(row['step']) == best['selected_step'])
    summary = dict(model=name, subject=subject, seed=seed, selected_step=best['selected_step'],
                   validation_mse_rad_s_squared=best['validation_mse'], completed_updates=len(batches),
                   lambda_speed_optimizer=coefficient, lambda_speed_rad_s_squared=stats['lambda_physical'] if mode else 0.,
                   speed_target=mode, film=spec['models'][name]['film'], reused_from=reused_from, **hashes)
    for key in ('training_total_optimizer', 'training_reg_optimizer', 'training_reg_rad_s_squared',
                'training_speed_mse', 'training_weighted_speed', 'weighted_speed_to_reg'):
        summary[key] = selected.get(key)
    files = ['selection_history.csv', 'validation_predictions.npz', 'gradient_diagnostics.csv']
    if reused_from:
        summary['reused_model_sha256'] = sha256(Path(reused_from) / 'model.pt')
    else:
        torch.save(dict(model=name, state_dict=best['state'], spec=spec, base=base, fit=summary, target_unit='rad/s',
                        speed_statistics=stats, dataset_fingerprint=data['fingerprint']), directory / 'model.pt')
        files.append('model.pt')
    td.csv_table(directory / 'selection_history.csv', history)
    td.csv_table(directory / 'gradient_diagnostics.csv', gradients)
    result = dict(fit=summary, diagnostic_windows=observation_indices,
                  files={file: sha256(directory/file) for file in files})
    write_json(directory / 'result.tmp', result)
    (directory / 'result.tmp').replace(directory / 'result.json')
    return result


def verify_pairing(fits):
    reference = fits['C0']
    for name, fit in fits.items():
        for key in ('td_initialization_sha256', 'shared_backbone_sha256', 'batch_sha256'):
            if fit[key] != reference[key]:
                raise ValueError(f'{name} is not paired with C0 on {key}')
        if name != 'C1' and fit['td_head_sha256'] != reference['td_head_sha256']:
            raise ValueError(f'{name} TD head initialization differs')
        if name in ('C2', 'C3', 'C4', 'C5') and fit['speed_encoder_sha256'] != fits['C2']['speed_encoder_sha256']:
            raise ValueError(f'{name} speed branch initialization differs')
    if fits['C4']['initialization_sha256'] != fits['C5']['initialization_sha256']:
        raise ValueError('Initial C4 and C5 models differ')


def smoke(spec, prior, prior_manifest, dataset, data, base, statistics, device):
    subject, seed = spec['subjects'][0], spec['seeds'][0]
    train = td.trials(dataset, data, base, subject, 'train')
    valid = td.trials(dataset, data, base, subject, 'validation')
    stats = statistics[subject]
    scale = base['network']['target_scale_rad_s']
    initial, hashes, rng = {}, {}, {}
    for name in MODES:
        initial[name], _, hashes[name] = setup(spec, base, name, train, seed)
        rng[name] = torch.random.get_rng_state()
        initial[name] = initial[name].to(device).eval()
    verify_pairing(hashes)
    assert all(torch.equal(state, rng['C0']) for state in rng.values())
    x = torch.as_tensor(valid['slow']['x'][:8], dtype=torch.float32, device=device)
    with torch.no_grad():
        reference = angular_prediction(initial['C0'](x))
        for name in MODES[2:]:
            result = initial[name](x)
            assert result['omega'].shape == result['z'].shape == (len(x), 1)
            assert result['u'].shape == result['gamma'].shape == result['beta'].shape == (len(x), 32)
            torch.testing.assert_close(result['omega'][:, 0], reference, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(result['gamma'], torch.ones_like(result['gamma']))
            torch.testing.assert_close(result['beta'], torch.zeros_like(result['beta']))
    flat = td.flattened(valid)
    old = td.reuse_m0(prior, prior_manifest, base, 'M0', subject, seed, prior_manifest['device'], flat,
                      speed_bin(flat['y'], data['speed_bins'][subject]), hashes['C0']['batch_sha256'],
                      hashes['C0']['td_initialization_sha256'])
    tiny = {**base, 'training': {**base['training'], 'updates': 2, 'validation_interval': 2}}
    pools = select_pools(train, tiny, seed)
    original, _ = _cnn(train, valid, pools, tiny, seed, device)
    saved = {}
    with TemporaryDirectory(prefix='csm_round1_check_') as temporary:
        root = Path(temporary)
        for name in MODES:
            result = save_job(root, spec, base, dataset, data, prior, prior_manifest, stats,
                              name, subject, seed, device, check=True)
            assert td.load_result(root, name, subject, seed) == result
            path = root / 'fits' / name / subject / f'seed_{seed}'
            checkpoint = torch.load(path / 'model.pt', map_location='cpu', weights_only=True)
            saved[name] = checkpoint['state_dict']
            if name in ('C2', 'C3', 'C4', 'C5'):
                mode = spec['models'][name]['speed_target']
                tt = tensors(train, speed_targets(mode, train, stats), device)
                observation, _ = fixed_batch(tt, seed, base['training']['batch_size'], device)
                initial[name].load_state_dict(saved[name])
                grad = gradient_diagnostics(initial[name], observation, stats['lambda_optimizer'], scale, 2, 'check')
                assert grad[1]['weighted_speed_gradient_l2'] > 0 and grad[0]['weighted_speed_gradient_l2'] > 0
                if name in ('C2', 'C3'):
                    assert grad[1]['primary_gradient_l2'] == 0
                else:
                    assert grad[1]['primary_gradient_l2'] > 0
                    with torch.no_grad():
                        model = initial[name].eval()
                        identity = model(x, mode='identity')
                        expected = model.output(identity['u'])*model.target_scale + model.target_mean
                        torch.testing.assert_close(identity['omega'], expected)
                        fixed = model(x, mode='fixed', fixed_z=.4)
                        torch.testing.assert_close(fixed['gamma'], fixed['gamma'][:1].expand_as(fixed['gamma']))
                        assert model(x)['gamma'].min() >= .5 and model(x)['gamma'].max() <= 1.5
                        torch.testing.assert_close(model(x, mode='gamma_only')['beta'], torch.zeros_like(fixed['beta']))
                        torch.testing.assert_close(model(x, mode='beta_only')['gamma'], torch.ones_like(fixed['gamma']))
    for key, state in original['state_dict'].items():
        torch.testing.assert_close(saved['C0'][key], state, rtol=0, atol=0)
    print(f'All six models passed two-update training checks on {device}; historical C0 sample match: {old is not None}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT)
    parser.add_argument('--device', choices=('cuda', 'cpu'))
    parser.add_argument('--workers', type=int)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--check', action='store_true', help='Run two-update checks in temporary storage')
    args = parser.parse_args()
    spec = read_json(args.config)
    device = args.device or ('cpu' if args.check else spec['device'])
    workers = spec['workers'] if args.workers is None else args.workers
    if not 1 <= workers <= 72 or args.check and args.resume:
        parser.error('Use 1–72 workers and choose either --check or --resume')
    if device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    moe, prior, prior_manifest, dataset, data, base, stats = context(spec)
    if args.check:
        smoke(spec, prior, prior_manifest, dataset, data, base, stats, device)
        return
    controls = {}
    for s,i in product(spec['subjects'], spec['seeds']):
        key = f'{s}/seed_{i}'
        controls[key] = {}
        for name in ('L0', 'L1-P10', 'L3-A2', 'L4-A2'):
            directory = prior / name / s / f'seed_{i}'
            controls[key][name] = dict(directory=str(directory), files={
                file: sha256(directory / file) for file in ('result.json', 'validation_predictions.npz')
                if (directory / file).is_file()})
    source_files = ('csm.py', 'csm_round1.py', 'moe_round1.py', 'moe.py', 'evaluation.py')
    snapshot = dict(config=spec, dataset_manifest=str(dataset), dataset_manifest_sha256=sha256(dataset),
                    dataset_fingerprint=data['fingerprint'], data_config=data['config'], base_td=base,
                    speed_stats=stats, prediction_scope='validation_only',
                    numerical_versions=dict(torch=str(torch.__version__), numpy=np.__version__,
                                            cuda=torch.version.cuda, python=sys.version, device=device,
                                            gpu=torch.cuda.get_device_name() if device == 'cuda' else None),
                    speed_edges={s: data['speed_bins'][s] for s in spec['subjects']},
                    split_scope={s: data['scope'][s] for s in spec['subjects']},
                    selection='minimum_equal_trial_unweighted_validation_mse',
                    validation_coverage=dict(windows=5898, low_windows=1644, low_adjacent_pairs=1364),
                    historical_controls=controls, reference_manifest_sha256=sha256(moe/'moe_screening_manifest.json'),
                    loss_manifest_sha256=sha256(prior/'screening_manifest.json'), config_sha256=sha256(args.config),
                    code={**td.code_hashes(), **{f: sha256(Path(__file__).with_name(f)) for f in source_files}})
    if args.resume:
        run = args.resume.resolve()
        if read_json(run/'csm_screen_manifest.json') != snapshot:
            raise ValueError('Resume requires the same code, dataset, configuration and device')
    else:
        run = new_run(configured_path(spec['output_root']), spec['method_version'])
        write_json(run/'csm_screen_manifest.json', snapshot)
    status_path = run/'run_status.json'
    previous = read_json(status_path) if status_path.exists() else {}
    if previous.get('state') == 'completed':
        print(f'Already completed: {run}')
        return
    jobs = list(product(MODES, spec['subjects'], spec['seeds']))
    results = {j: value for j in jobs if (value := td.load_result(run, *j)) is not None}
    pending = [j for j in jobs if j not in results]
    status = dict(state='training', total=len(jobs), completed=len(results), workers=workers,
                  failure_history=previous.get('failure_history', []))
    write_json(status_path, status)
    print(f'CSM output: {run}. {len(pending)} pending fits on {device}; {workers} workers.', flush=True)
    failures = []
    try:
        if pending:
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as executor:
                futures = {executor.submit(save_job, run, spec, base, dataset, data, prior, prior_manifest,
                                           stats[j[1]], *j, device): j for j in pending}
                for future in as_completed(futures):
                    job = futures[future]
                    try:
                        results[job] = future.result()
                    except Exception as exc:
                        failures.append(dict(model=job[0], subject=job[1], seed=job[2], error=str(exc),
                                             traceback=''.join(traceback.format_exception(exc))))
                        print(f'Failed {job}: {exc}', file=sys.stderr, flush=True)
                    else:
                        print(f'{len(results)}/{len(jobs)} {job}', flush=True)
                    status.update(completed=len(results), failure_history=previous.get('failure_history', [])+failures)
                    write_json(status_path, status)
        completed = [results[j]['fit'] for j in jobs if j in results]
        td.csv_table(run/'fit_summary.csv', completed)
        diagnostic_rows = []
        for name, subject, seed in (job for job in jobs if job in results):
            path = run/'fits'/name/subject/f'seed_{seed}'/'gradient_diagnostics.csv'
            with path.open(encoding='utf-8-sig', newline='') as stream:
                diagnostic_rows.extend(dict(model=name, subject=subject, seed=seed, **row)
                                       for row in csv.DictReader(stream))
        td.csv_table(run/'gradient_diagnostics.csv', diagnostic_rows)
        if failures:
            raise RuntimeError(f'{len(failures)} fits failed. Resume this run to retry unfinished fits.')
        for s,i in product(spec['subjects'], spec['seeds']):
            verify_pairing({m: results[m,s,i]['fit'] for m in MODES})
        status.update(state='completed', reused_c0=sum(bool(r['reused_from']) for r in completed))
        print(f'Training and validation prediction export complete: {run}', flush=True)
    except BaseException as exc:
        status.update(state='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        write_json(status_path, status)


if __name__ == '__main__':
    main()
