"""Train the first expert-supervised ULTra-MoCap models and save predictions."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import multiprocessing as mp
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback

from . import moe_round1 as td
from .data import ROOT, SPEEDS, configured_path, read_json, write_json
from .evaluation import speed_bin
from .moe import expert_regression, instantaneous_class, make_model, state_hash
from .training import new_run, select_pools
from src.preprocessing.emg import sha256

np, torch = td.np, td.torch
DEFAULT = ROOT / 'configs/ultra_speed_decoding/cnn_lstm_moe_ers.json'
MODELS = {
    'M6': {'parent': 'M3', 'supervision': 'trial'},
    'M7': {'parent': 'M4', 'supervision': 'instant'},
}
PAIR_FIELDS = ('batch_sha256', 'backbone_sha256', 'initialization_sha256', 'parameter_count',
               'sigma_train', 'lambda_gate', 'completed_updates')


def context(spec):
    if spec['models'] != MODELS or spec['expert_coefficient'] != .5:
        raise ValueError('The frozen ERS protocol calls for M6 and M7 with lambda_e=0.5')
    previous = configured_path(spec['moe_reference_run'])
    manifest = read_json(previous / 'moe_screening_manifest.json')
    status = read_json(previous / 'run_status.json')
    parent_spec = manifest['config']
    loss_run, loss_manifest, dataset_path, data, base = td.context(parent_spec)
    if (status['state'] != 'completed' or status['total'] != 60 or status['completed'] != 60
            or manifest['fingerprint'] != data['fingerprint'] or manifest['base'] != base
            or manifest['dataset_manifest_sha256'] != sha256(dataset_path)
            or manifest['evaluation_scope'] != 'validation_only' or spec['device'] != manifest['device']
            or spec['subjects'] != parent_spec['subjects'] or spec['seeds'] != parent_spec['seeds']
            or any(manifest['speed_edges'][s] != data['speed_bins'][s] for s in spec['subjects'])):
        raise ValueError('Archived MoE scope differs from the ERS training protocol')
    return previous, manifest, loss_run, loss_manifest, dataset_path, data, base


def references(spec, previous, loss_run):
    archived = {}
    for subject, seed in product(spec['subjects'], spec['seeds']):
        key = f'{subject}/seed_{seed}'
        entries = {}
        for name in td.MODELS:
            result = td.load_result(previous, name, subject, seed)
            if result is None:
                raise FileNotFoundError(f'Archived {name} missing for {key}')
            directory = previous / 'fits' / name / subject / f'seed_{seed}'
            entries[name] = dict(fit={k: result['fit'][k] for k in PAIR_FIELDS},
                                 artifacts={**result['files'], 'result.json': sha256(directory / 'result.json')},
                                 directory=str(directory))
        for name in ('L1-P10', 'L3-A2', 'L4-A2'):
            directory = loss_run / name / subject / f'seed_{seed}'
            entries[name] = dict(directory=str(directory), artifacts={
                file: sha256(directory / file) for file in ('validation_predictions.npz', 'result.json')})
        archived[key] = entries
    return archived


def prepare(spec, parent_spec, base, train, seed, name):
    torch.set_num_threads(base['training']['threads'])
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    pools = select_pools(train, base, seed)
    batches, batch_hash = td.schedule(pools, base['training'], seed)
    mean, scale = td.scaler(train, pools)
    parent = spec['models'][name]['parent']
    model, _, trunk_hash = make_model(mean, scale, base['network'], parent_spec, parent)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if count != td.COUNTS[parent]:
        raise ValueError(f'ERS parameter count differs from {parent}')
    sigma = float(np.sqrt(np.mean(np.concatenate([train[s]['y'] for s in SPEEDS])**2)))
    gate = parent_spec['auxiliary_factor'] * sigma**2 / base['network']['target_scale_rad_s']**2
    return model, batches, dict(batch_sha256=batch_hash, backbone_sha256=trunk_hash,
                                initialization_sha256=state_hash(model.state_dict()), parameter_count=count,
                                completed_updates=len(batches), sigma_train=sigma, lambda_gate=gate)


def check_pair(current, reference, fields=PAIR_FIELDS):
    differences = [key for key in fields if current[key] != reference[key]]
    if differences:
        raise ValueError(f"ERS pairing differs from parent on {', '.join(differences)}")


def train_one(run, spec, parent_manifest, dataset_path, data, base, archive, name, subject, seed, device,
              *, short_check=False):
    directory = run / 'fits' / name / subject / f'seed_{seed}'
    directory.mkdir(parents=True, exist_ok=True)
    train = td.trials(dataset_path, data, base, subject, 'train')
    validation = td.trials(dataset_path, data, base, subject, 'validation')
    valid = td.flattened(validation)
    edges = data['speed_bins'][subject]
    bins = speed_bin(valid['y'], edges)
    parent = spec['models'][name]['parent']
    parent_path = Path(archive['directory']) / 'validation_predictions.npz'
    if sha256(parent_path) != archive['artifacts'][parent_path.name]:
        raise ValueError('Archived parent predictions changed')
    td.archive(parent_path, valid, bins)
    model, batches, pairing = prepare(spec, parent_manifest['config'], base, train, seed, name)
    if not short_check:
        check_pair(pairing, archive['fit'])
    else:
        # Short checks have the historical initialization and a shortened batch sequence.
        check_pair(pairing, archive['fit'], tuple(k for k in PAIR_FIELDS if k not in (
            'batch_sha256', 'completed_updates')))
    model = model.to(device)
    coefficient = spec['expert_coefficient']
    best, history = td.fit(model, parent, train, validation, batches, base, edges,
                           pairing['lambda_gate'], seed, device, expert_coefficient=coefficient)
    prediction, logits, gates, experts = td.predict_arrays(model, valid['x'], device)
    training_gates = td.predict_arrays(model, td.flattened(train)['x'], device)[2]
    if not all(np.isfinite(x).all() for x in (prediction, logits, gates, experts, training_gates)):
        raise ValueError('Nonfinite saved predictions or routing weights')
    trial_class = np.array([SPEEDS.index(s) for s in valid['trial']])
    instant = instantaneous_class(valid['y'], edges)
    offsets = np.concatenate([np.arange(len(validation[s]['y'])) for s in SPEEDS])
    np.savez_compressed(directory / 'validation_predictions.npz', window_index=offsets, time_seconds=valid['time'],
                        trial_speed=valid['trial'], actual_rad_s=valid['y'], speed_bin=bins, trial_class=trial_class,
                        instant_class=instant, supervised_class=trial_class if parent == 'M3' else instant,
                        predicted_rad_s=prediction, logits=logits, gates=gates, experts_rad_s=experts,
                        training_mean_gates=training_gates.mean(axis=0))
    selected = next(row for row in history if row['step'] == best['selected_step'])
    record = dict(model=name, parent=parent, subject=subject, seed=seed, lambda_expert=coefficient,
                  reused_from=None, **pairing,
                  selected_step=best['selected_step'], selection_validation_mse=best['validation_mse'],
                  **{k: selected[k] for k in ('training_total', 'training_reg', 'training_gate', 'training_expert',
                                               'training_weighted_gate', 'training_weighted_expert',
                                               'weighted_gate_to_reg', 'weighted_expert_to_reg')})
    for k in range(3):
        record[f'class_{k}_windows'] = sum(row[f'class_{k}_windows'] for row in history)
        record[f'class_{k}_missing_batches'] = sum(row[f'class_{k}_missing_batches'] for row in history)
        record[f'expert_{k}_selected_interval_mse'] = selected[f'expert_{k}_training_class_mse']
    if sum(record[f'class_{k}_windows'] for k in range(3)) != len(batches) * base['training']['batch_size']:
        raise ValueError('Class counts do not cover all training samples')
    torch.save(dict(fit=record, state_dict=best['state'], architecture_config=parent_manifest['config'], base=base,
                    target_unit='rad/s', dataset_fingerprint=data['fingerprint']), directory / 'model.pt')
    td.csv_table(directory / 'selection_history.csv', history)
    files = ('model.pt', 'selection_history.csv', 'validation_predictions.npz')
    result = dict(fit=record, files={file: sha256(directory / file) for file in files})
    write_json(directory / 'result.tmp', result)
    (directory / 'result.tmp').replace(directory / 'result.json')
    return result


def check_objective():
    outputs = torch.tensor([[1., 8., 7.], [3., 9., 2.], [5., 2., 9.], [2., 3., 4.]], requires_grad=True)
    target = torch.zeros(4)
    labels = torch.tensor([0, 0, 1, 2])
    loss, counts, _ = expert_regression(outputs, target, labels, 1.)
    torch.testing.assert_close(loss, torch.tensor(25/3))
    torch.testing.assert_close(counts, torch.tensor([2, 1, 1]))
    missing, _, _ = expert_regression(outputs[:3], target[:3], labels[:3], 1.)
    single, _, _ = expert_regression(outputs[:2], target[:2], labels[:2], 1.)
    torch.testing.assert_close(missing, torch.tensor(4.5))
    torch.testing.assert_close(single, torch.tensor(5.))
    gradient, = torch.autograd.grad(loss, outputs)
    assigned = torch.nn.functional.one_hot(labels, num_classes=3).bool()
    assert (gradient[assigned] != 0).all() and (gradient[~assigned] == 0).all()
    changed = torch.where(assigned, outputs, outputs + 100)
    torch.testing.assert_close(expert_regression(changed, target, labels, 1.)[0], loss)
    torch.testing.assert_close(expert_regression(outputs, target, labels, 2.)[0], loss / 4)
    edges = dict(low_upper_rad_s=1., medium_upper_rad_s=2.)
    np.testing.assert_array_equal(instantaneous_class(np.array([-2.1, -2, -1, 0, 1, 2, 2.1]), edges),
                                  [2, 1, 0, 0, 0, 1, 2])


def smoke(spec, parent_manifest, dataset_path, data, base, archived, device):
    check_objective()
    subject, seed = spec['subjects'][0], spec['seeds'][0]
    tiny = {**base, 'training': {**base['training'], 'updates': 2, 'validation_interval': 2}}
    train = td.trials(dataset_path, data, base, subject, 'train')
    validation = td.trials(dataset_path, data, base, subject, 'validation')
    edges = data['speed_bins'][subject]
    with TemporaryDirectory(prefix='moe_ers_check_') as temporary:
        root = Path(temporary)
        for name, variant in MODELS.items():
            parent = variant['parent']
            archived_parent = archived[f'{subject}/seed_{seed}'][parent]
            _, _, actual = prepare(spec, parent_manifest['config'], base, train, seed, name)
            check_pair(actual, archived_parent['fit'])
            states = []
            for coefficient in (None, 0.):
                model, batches, pairing = prepare(spec, parent_manifest['config'], tiny, train, seed, name)
                best, _ = td.fit(model.to(device), parent, train, validation, batches, tiny, edges,
                                 pairing['lambda_gate'], seed, device, expert_coefficient=coefficient)
                states.append(best['state'])
            for key in states[0]:
                torch.testing.assert_close(states[0][key], states[1][key], rtol=0, atol=0)
            model, _, _ = prepare(spec, parent_manifest['config'], tiny, train, seed, name)
            model = model.to(device).eval()
            x = torch.as_tensor(validation['slow']['x'][:8], dtype=torch.float32, device=device)
            with torch.no_grad():
                reference_prediction = model(x)[0]
            prediction, logits, gates, experts = model(x)
            labels = torch.arange(len(x), device=device) % 3
            y = experts.detach()[torch.arange(len(x), device=device), labels] + 1
            objective = expert_regression(experts, y, labels, base['network']['target_scale_rad_s'])[0]
            alternate_gates = torch.softmax(-logits.detach(), dim=-1)
            torch.testing.assert_close((gates * experts).sum(dim=-1), prediction, rtol=1e-5, atol=1e-6)
            alternate_prediction = (alternate_gates * experts).sum(dim=-1)
            assert not torch.equal(prediction, alternate_prediction)
            # The ERS term consumes the expert outputs, independently of the fusion weights.
            torch.testing.assert_close(expert_regression(experts, y, labels, base['network']['target_scale_rad_s'])[0],
                                       objective, rtol=0, atol=0)
            with torch.no_grad():
                torch.testing.assert_close(model(x)[0], reference_prediction, rtol=0, atol=0)
            objective.backward()
            assert model.gate[0].weight.grad is None
            assert model.encoder.conv1.weight.grad is not None
            assert len({e[0].weight.data_ptr() for e in model.experts}) == 3
            result = train_one(root, spec, parent_manifest, dataset_path, data, tiny, archived_parent,
                               name, subject, seed, device, short_check=True)
            assert result['fit']['training_expert'] > 0
            assert td.load_result(root, name, subject, seed)['fit']['selected_step'] == 2
    print(f'ERS loss and gradients, parent pairing, lambda_e=0 parity and artifact export passed on {device}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--check', action='store_true', help='Run synthetic and two-update checks in temporary storage')
    parser.add_argument('--check-device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    spec = read_json(args.config)
    workers = spec['workers'] if args.workers is None else args.workers
    device = args.check_device if args.check else spec['device']
    if not 1 <= workers <= 24 or (args.check and args.resume):
        parser.error('Use 1–24 workers and choose either --check or --resume')
    if device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    previous, parent, loss_run, loss_manifest, dataset_path, data, base = context(spec)
    archive = references(spec, previous, loss_run)
    if args.check:
        smoke(spec, parent, dataset_path, data, base, archive, device)
        return
    check_objective()
    file_names = ('moe.py', 'moe_round1.py', 'moe_ers.py', 'evaluation.py')
    snapshot = dict(config=spec, base_td=base, moe_architecture=parent['config'], dataset_path=str(dataset_path),
                    dataset_fingerprint=data['fingerprint'], dataset_manifest_sha256=sha256(dataset_path),
                    parent_manifest_sha256=sha256(previous / 'moe_screening_manifest.json'),
                    loss_manifest_sha256=sha256(loss_run / 'screening_manifest.json'),
                    config_sha256=sha256(args.config), prediction_scope='validation_only',
                    selected_splits={s: data['scope'][s] for s in spec['subjects']},
                    speed_edges={s: data['speed_bins'][s] for s in spec['subjects']},
                    subject_calibration=parent['gate_calibration'],
                    code={**td.code_hashes(), **{f: sha256(Path(__file__).with_name(f)) for f in file_names}},
                    environment=dict(python=sys.version, torch=str(torch.__version__), cuda=torch.version.cuda,
                                     numpy=np.__version__, device=device,
                                     gpu=torch.cuda.get_device_name() if device == 'cuda' else None),
                    references=archive)
    if args.resume:
        run = args.resume.resolve()
        if read_json(run / 'moe_ers_manifest.json') != snapshot:
            raise ValueError('Resume requires matching data, reference artifacts, code and training environment')
    else:
        run = new_run(configured_path(spec['output_root']), spec['method_version'])
        write_json(run / 'moe_ers_manifest.json', snapshot)
    status_path = run / 'run_status.json'
    previous_status = read_json(status_path) if status_path.exists() else {}
    if previous_status.get('state') == 'completed':
        print(f'Already completed: {run}')
        return
    jobs = list(product(MODELS, spec['subjects'], spec['seeds']))
    results, pending = {}, []
    for job in jobs:
        name, subject, seed = job
        result = td.load_result(run, *job)
        archived_parent = archive[f'{subject}/seed_{seed}'][MODELS[name]['parent']]
        if result is None:
            pending.append((job, archived_parent))
        else:
            check_pair(result['fit'], archived_parent['fit'])
            results[job] = result
    failure_history = previous_status.get('failure_history', [])
    failures = []
    status = dict(state='training', total=len(jobs), completed=len(results), workers=workers, failure_history=failure_history)
    write_json(status_path, status)
    print(f'ERS output: {run}; {len(pending)} fits on {device}, {workers} workers', flush=True)
    try:
        if pending:
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as executor:
                futures = {executor.submit(train_one, run, spec, parent, dataset_path, data, base, source,
                                           *job, device): job for job, source in pending}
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
                    status.update(completed=len(results), failure_history=failure_history + failures)
                    write_json(status_path, status)
        td.csv_table(run / 'fit_summary.csv', [results[job]['fit'] for job in jobs if job in results])
        if failures:
            raise RuntimeError(f'{len(failures)} fits failed. Resume this run to retry unfinished fits.')
        status['state'] = 'completed'
        print(f'Training and validation prediction export complete: {run}', flush=True)
    except BaseException as exc:
        status.update(state='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        write_json(status_path, status)


if __name__ == '__main__':
    main()
