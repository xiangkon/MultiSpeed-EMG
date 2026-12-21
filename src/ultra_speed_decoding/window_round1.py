"""Stage B: train four TD history lengths on a shared target grid."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from itertools import product
import multiprocessing as mp
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback

from . import moe_round1 as td
from .additional_models import _network, validate_config
from .data import ROOT, SPEEDS, configured_path, digest, read_json, verify_dataset, write_json
from .moe import state_hash
from .training import new_run, select_pools
from .window_common import TRAINING_SPLITS, array_hash, build_subject
from src.preprocessing.emg import sha256

np, torch = td.np, td.torch
DEFAULT = ROOT / 'configs/ultra_speed_decoding/td_window_length_screening.json'
LENGTHS = {'W100': 100, 'W200': 200, 'W400': 400, 'W600': 600}


def context(spec):
    source = configured_path(spec['reference_study'])
    history = read_json(source)
    dataset = Path(history['dataset_manifest'])
    data = verify_dataset(dataset)
    base = history['training_configs']['mixed']['config']
    validate_config(base)
    ds = data['config']
    actual_training = {**base['training'], 'optimizer': 'adam', 'dropout': base['network']['dropout']}
    if (spec['window_ms'] != LENGTHS or spec['subwindow_ms'] != 10 or spec['stride_ms'] != ds['stride_ms']
            or ds['sample_rate_hz'] != 2000 or ds['kinematic_rate_hz'] != 100 or ds['window_ms'] != 200
            or base['condition'] != 'mixed' or base['model'] != 'cnn_lstm'
            or spec['target_unit'] != base['target_unit'] or history['dataset_fingerprint'] != data['fingerprint']
            or sha256(dataset) != history['dataset_manifest_sha256']
            or sha256(Path(data['dataset_config_path'])) != data['source_dataset_config_sha256']
            or len(spec['subjects']) != 6 or len(set(spec['subjects'])) != 6
            or not set(spec['subjects']).issubset(data['subjects'])
            or set(spec['subjects']) & set(data['excluded_subjects'])
            or spec['seeds'] != base['training']['seeds'][:2]
            or not all(actual_training.get(k) == v for k,v in spec['training'].items())):
        raise ValueError('Stage B configuration or original TD protocol differs')
    return source, dataset, data, base


def prepare_dataset(directory, dataset, data, spec):
    directory.mkdir(parents=True, exist_ok=False)
    coverage, subjects = [], {}
    for subject in spec['subjects']:
        arrays, scaler, rows, reuse = build_subject(dataset, data, subject, spec)
        coverage.extend(rows)
        subject_dir = directory / subject
        subject_dir.mkdir()
        files = {}
        for (split, speed), values in arrays.items():
            stem = f'{split}_{speed}.npz'
            np.savez_compressed(subject_dir / stem, **values)
            features = {name: array_hash(values['x'][..., -(ms//spec['subwindow_ms']):], values['y'], values['tick'])
                        for name, ms in spec['window_ms'].items()}
            files[f'{split}/{speed}'] = dict(file=stem, sha256=sha256(subject_dir/stem),
                                             windows=len(values['y']), feature_hashes=features,
                                             target_hash=array_hash(values['tick'], values['y']))
        if not any(reuse['removed'].values()) and reuse['same_original_scaler_on_common_train']:
            reuse['decision'] = 'refit_to_apply_frozen_unique_physical_subwindow_protocol'
        else:
            reuse['decision'] = 'refit_due_to_common_support_or_shared_scaler_change'
        subjects[subject] = dict(files=files, scaler=scaler, W200=reuse)
        print(f"{subject}: common domain dropped {reuse['removed']['train']} train / "
              f"{reuse['removed']['validation']} validation targets; W200 will be fitted.", flush=True)
    lengths = {name: digest(dict(source=data['fingerprint'], length_ms=ms,
                                subjects={s: {'scaler': item['scaler'],
                                              'files': {k: v['feature_hashes'][name] for k,v in item['files'].items()}}
                                          for s,item in subjects.items()}))
               for name, ms in spec['window_ms'].items()}
    result = dict(version=spec['data_version'], original_fingerprint=data['fingerprint'], subjects=subjects,
                  window_ms=spec['window_ms'], fingerprints_by_length=lengths, splits=list(TRAINING_SPLITS),
                  target_key=['subject', 'trial_id', 'ik_tick'], normalization=spec['normalization'],
                  alignment='EMG [target_time - window, target_time) on the verified original TD clock',
                  coverage_denominator='historical frozen W200 target grid', speed_bins=data['speed_bins'])
    td.csv_table(directory/'coverage.csv', coverage)
    write_json(directory/'window_common_manifest.json', result)
    return result


def load_subject(directory, manifest, spec, subject, model):
    info = manifest['subjects'][subject]
    result = {}
    subwindows = spec['window_ms'][model]//spec['subwindow_ms']
    for split,speed in product(TRAINING_SPLITS, SPEEDS):
        record = info['files'][f'{split}/{speed}']
        path = directory/subject/record['file']
        if sha256(path) != record['sha256']:
            raise ValueError(f'Prepared common features changed: {path}')
        with np.load(path, allow_pickle=False) as archive:
            values = {k: archive[k] for k in archive.files}
        values['x'] = np.ascontiguousarray(values['x'][..., -subwindows:])
        if array_hash(values['x'], values['y'], values['tick']) != record['feature_hashes'][model]:
            raise ValueError(f'Window length or common targets changed: {path}/{model}')
        result[split, speed] = values
    return ({s: result['train',s] for s in SPEEDS}, {s: result['validation',s] for s in SPEEDS}, info['scaler'])


def model_and_batches(spec, base, train, scaler, name, seed):
    torch.set_num_threads(base['training']['threads'])
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    options = {**base['network'], 'sequence_length': spec['window_ms'][name]//spec['subwindow_ms']}
    model = _network(scaler['mean'], scaler['scale'], options)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if parameters != spec['expected_parameters']:
        raise ValueError(f'{name} has {parameters} parameters instead of {spec["expected_parameters"]}')
    pools = select_pools(train, base, seed)
    batches, batch_hash = td.schedule(pools, base['training'], seed)
    return model, options, batches, dict(parameter_count=parameters, batch_sha256=batch_hash,
                                        initialization_sha256=state_hash(model.state_dict()))


def synchronize(device):
    if device == 'cuda':
        torch.cuda.synchronize()


def fit(model, options, batches, base, train, valid, seed, device):
    budget = base['training']
    scale = options['target_scale_rad_s']
    optimizer = torch.optim.Adam(model.parameters(), lr=budget['learning_rate'])

    def tensors(trials):
        return {s: (input_tensors(trials[s], device),
                    torch.as_tensor(trials[s]['y'], dtype=torch.float32, device=device)) for s in SPEEDS}

    training, validation = tensors(train), tensors(valid)
    best = None
    history, segment = [], []
    synchronize(device)
    start = perf_counter()
    for step, indices in enumerate(batches, 1):
        model.train()
        batches_xy = []
        for speed, index in zip(SPEEDS, indices):
            x, y = training[speed]
            ix = torch.as_tensor(index, device=device)
            batches_xy.append(tuple(a[ix] for a in x)+(y[ix],))
        *x, y = (torch.cat(parts) for parts in zip(*batches_xy))
        optimizer.zero_grad(set_to_none=True)
        loss = ((model(*x)[:,0]-y)/scale).square().mean()
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite training objective at update {step}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), budget['gradient_clip'], error_if_nonfinite=True)
        optimizer.step()
        segment.append(loss.detach())
        if step % budget['validation_interval'] and step != len(batches):
            continue
        model.eval()
        with torch.no_grad():
            errors = {s: float((model(*a)[:,0]-b).square().mean().cpu()) for s,(a,b) in validation.items()}
        score = float(np.mean(list(errors.values())))
        if not np.isfinite(score):
            raise ValueError(f'Nonfinite validation MSE at update {step}')
        history.append(dict(seed=seed, step=step, training_batch_mse_rad_s_squared=
                            float(torch.stack(segment).mean().cpu())*scale**2,
                            validation_mse_rad_s_squared=score, **{f'validation_{s}_mse': v for s,v in errors.items()}))
        segment.clear()
        if best is None or score < best['validation_mse_rad_s_squared']:
            best = dict(selected_step=step, validation_mse_rad_s_squared=score,
                        state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
    synchronize(device)
    duration = perf_counter()-start
    model.load_state_dict(best['state_dict'])
    return best, history, duration


def input_tensors(trial, device, rows=slice(None)):
    keys = ('x','summary') if 'summary' in trial else ('x',)
    return tuple(torch.as_tensor(trial[k][rows],dtype=torch.float32,device=device) for k in keys)


def infer(model, trial, device):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(*input_tensors(trial,device,slice(i,i+256)))[:,0]
                          for i in range(0,len(trial['x']),256)]).cpu().numpy()


def run_job(run, manifest, spec, base, name, subject, seed, device, *, short=False):
    folder = run/'fits'/name/subject/f'seed_{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    train, valid, scaler = load_subject(run/'data', manifest, spec, subject, name)
    model, options, batches, pairing = model_and_batches(spec, base, train, scaler, name, seed)
    if short:
        batches = batches[:2]
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    model = model.to(device)
    best, history, elapsed = fit(model, options, batches, base, train, valid, seed, device)
    peak_bytes = torch.cuda.max_memory_allocated() if device == 'cuda' else None
    synchronize(device)
    inference_start = perf_counter()
    predictions = {s:infer(model, valid[s], device) for s in SPEEDS}
    synchronize(device)
    inference_seconds = perf_counter()-inference_start
    if not all(np.isfinite(y).all() for y in predictions.values()):
        raise ValueError('Nonfinite exported predictions')
    trial_labels = np.repeat(SPEEDS, [len(valid[s]['y']) for s in SPEEDS])
    ids = np.repeat([valid[s]['trial_id'].item() for s in SPEEDS], [len(valid[s]['y']) for s in SPEEDS])
    out = {k: np.concatenate([valid[s][k] for s in SPEEDS]) for k in (
        'time','tick','speed_bin','cycle_in_split','frozen_index','emg_end_index_in_effective_trial')}
    output = dict(time_seconds=out.pop('time'), ik_tick=out.pop('tick'), trial_speed=trial_labels, trial_id=ids,
                  actual_rad_s=np.concatenate([valid[s]['y'] for s in SPEEDS]),
                  predicted_rad_s=np.concatenate([predictions[s] for s in SPEEDS]), **out)
    np.savez_compressed(folder/'validation_predictions.npz', **output)
    record = dict(model=name, subject=subject, seed=seed, target_unit='rad/s', **pairing, reused_from=None,
                  completed_updates=len(batches), window_ms=spec['window_ms'][name], train_seconds=elapsed,
                  inference_export_seconds=inference_seconds, inference_windows=len(ids),
                  cuda_peak_allocated_bytes=peak_bytes, selected_step=best['selected_step'],
                  validation_mse_rad_s_squared=best['validation_mse_rad_s_squared'],
                  data_fingerprint=manifest['fingerprints_by_length'][name])
    torch.save({**record, **best, 'network': options}, folder/'model.pt')
    td.csv_table(folder/'selection_history.csv', history)
    files = ('model.pt','selection_history.csv','validation_predictions.npz')
    result = dict(fit=record, files={file:sha256(folder/file) for file in files})
    write_json(folder/'result.tmp', result)
    (folder/'result.tmp').replace(folder/'result.json')
    return result


def verify_pairing(fits):
    for key in ('batch_sha256', 'initialization_sha256', 'parameter_count'):
        if len({fit[key] for fit in fits}) != 1:
            raise ValueError(f'Window lengths did not share {key}')


def check(spec, dataset, data, base, device):
    with TemporaryDirectory(prefix='td_window_check_') as location:
        root = Path(location)
        manifest = prepare_dataset(root/'data', dataset, data, spec)
        subject = spec['subjects'][0]
        fits, archives = [], {}
        for length in spec['window_ms']:
            result = run_job(root, manifest, spec, base, length, subject, 0, device, short=True)
            fit = td.load_result(root, length, subject, 0)['fit']
            assert fit == result['fit'] and fit['completed_updates'] == 2
            fits.append(fit)
            directory = root/'fits'/length/subject/'seed_0'
            with np.load(directory/'validation_predictions.npz', allow_pickle=False) as archive:
                archives[length] = {k:archive[k] for k in ('actual_rad_s','trial_id','time_seconds','ik_tick','speed_bin')}
        verify_pairing(fits)
        for length in ('W100','W400','W600'):
            for key in archives['W200']:
                np.testing.assert_array_equal(archives[length][key], archives['W200'][key])
    print(f'All frozen train/validation windows checked; four lengths passed two training updates on {device}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT)
    parser.add_argument('--device', choices=('cuda','cpu'))
    parser.add_argument('--workers', type=int)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--check', action='store_true', help='Prepare frozen inputs and run four two-update smoke fits')
    args = parser.parse_args()
    spec = read_json(args.config)
    device = args.device or ('cpu' if args.check else spec['device'])
    workers = spec['workers'] if args.workers is None else args.workers
    if not 1 <= workers <= 48 or args.resume and args.check:
        parser.error('Use 1–48 workers and choose either --resume or --check')
    if device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    reference, dataset, data, base = context(spec)
    if args.check:
        check(spec, dataset, data, base, device)
        return
    code_files = ('window_common.py','window_round1.py','moe_round1.py','moe.py','evaluation.py')
    frozen = dict(config=spec, base_td=base, data_fingerprint=data['fingerprint'],
                  dataset_manifest=str(dataset), dataset_manifest_sha256=sha256(dataset),
                  reference_study_sha256=sha256(reference), config_sha256=sha256(args.config),
                  code={**td.code_hashes(), **{f:sha256(Path(__file__).with_name(f)) for f in code_files}},
                  environment=dict(device=device, python=sys.version, torch=str(torch.__version__),
                                   numpy=np.__version__, cuda=torch.version.cuda,
                                   gpu=torch.cuda.get_device_name() if device=='cuda' else None),
                  split_scope={s:{speed:{part:data['scope'][s][speed]['splits'][part] for part in TRAINING_SPLITS}
                                  for speed in SPEEDS} for s in spec['subjects']},
                  selection='equal_trial_unweighted_validation_MSE',
                  timing='wall-clock per fit and validation inference export; workers may share one device',
                  W200_policy='fit_on_common_support_using_shared_unique_subwindow_scaler')
    if args.resume:
        run = args.resume.resolve()
        snapshot = read_json(run/'window_screen_manifest.json')
        if {k:v for k,v in snapshot.items() if k!='common_manifest_sha256'} != frozen:
            raise ValueError('Resume requires unchanged data, configuration, code and device')
        data_manifest = run/'data'/'window_common_manifest.json'
        if sha256(data_manifest) != snapshot['common_manifest_sha256']:
            raise ValueError('Common input manifest changed')
        manifest = read_json(data_manifest)
    else:
        run = new_run(configured_path(spec['output_root']), spec['method_version'])
        print(f'Preparing frozen Stage B inputs in {run}', flush=True)
        try:
            manifest = prepare_dataset(run/'data', dataset, data, spec)
            write_json(run/'window_screen_manifest.json', {**frozen, 'common_manifest_sha256':
                                                           sha256(run/'data'/'window_common_manifest.json')})
        except BaseException as exc:
            write_json(run/'run_status.json', dict(state='data_preparation_failed', error=str(exc)))
            raise
    status_path = run/'run_status.json'
    previous = read_json(status_path) if status_path.exists() else {}
    if previous.get('state') == 'completed':
        print(f'Already completed: {run}')
        return
    jobs = list(product(spec['window_ms'], spec['subjects'], spec['seeds']))
    results = {j:value for j in jobs if (value := td.load_result(run,*j)) is not None}
    pending = [j for j in jobs if j not in results]
    status = dict(state='training', total=len(jobs), completed=len(results), workers=workers,
                  failure_history=previous.get('failure_history',[]))
    write_json(status_path,status)
    print(f'{len(pending)} pending fits on {device}; {workers} workers. {run}',flush=True)
    failures = []
    try:
        if pending:
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as executor:
                futures = {executor.submit(run_job,run,manifest,spec,base,*j,device):j for j in pending}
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
                    status.update(completed=len(results), failure_history=previous.get('failure_history',[])+failures)
                    write_json(status_path,status)
        td.csv_table(run/'fit_summary.csv',[results[j]['fit'] for j in jobs if j in results])
        if failures:
            raise RuntimeError(f'{len(failures)} fits failed. Resume to retry unfinished fits.')
        for s,i in product(spec['subjects'],spec['seeds']):
            verify_pairing([results[m,s,i]['fit'] for m in spec['window_ms']])
        status['state'] = 'completed'
        print(f'Training and validation prediction export complete: {run}',flush=True)
    except BaseException as exc:
        status.update(state='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        write_json(status_path,status)


if __name__ == '__main__':
    main()
