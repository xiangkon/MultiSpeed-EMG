"""Shared waveform training and evaluation for RawSAT, GTCA-Net and the baselines."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import hashlib
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from src.preprocessing.emg import sha256
from .cohort import LEGACY_SUBJECTS, waveform_cohort
from .data import ROOT, SPEEDS, configured_path, read_json, write_json
from .evaluation import BINS, write_csv
from .extended_evaluation import _matrix, _score, plot_performance_matrices
from .gtca_losses import GTCA_LOSSES
from .raw_ablation import baseline_context, load_trial_inputs, raw_scaler
from .raw_sat import RawSAT, build_raw_sat
from .raw_waveform_controls import WaveformControl
from .structured_trial_losses import prepare_structured_loss
from .training import SpeedMLP, balanced_scaler, select_pools
from .trial_losses import prepare_trial_loss


CONFIG = ROOT/'configs/ultra_speed_decoding/raw_sat_matrix.json'


def array_hash(*arrays):
    """Match the archived batch schedule digest, including dtype and shape."""
    result = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        result.update(f'{a.dtype.str}:{a.shape}:'.encode())
        result.update(a.tobytes())
    return result.hexdigest()


def waveform(blocked):
    return np.ascontiguousarray(blocked.transpose(0, 2, 3, 1).reshape(-1, 2, RawSAT.samples))


def fit(train, valid, cfg, seed, variance_floor, expected_pools, *, steps=None, control=None,
        ablation=None, trial_loss=None, mlp=False):
    """Fit one seed with the shared speed-balanced schedule and physical validation MSE."""
    budget, speeds = cfg['training'], cfg['training_speeds']
    steps = budget['updates'] if steps is None else steps
    torch.set_num_threads(budget['threads'])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    pools = select_pools(train,cfg,seed)
    assert set(pools)==set(expected_pools)
    for speed in speeds:
        np.testing.assert_array_equal(pools[speed],expected_pools[speed])
    q = cfg['network']['target_scale_rad_s']
    if mlp:
        model = SpeedMLP(*balanced_scaler(train,pools),cfg['network']).cuda()
    else:
        scaler = raw_scaler(train,pools,variance_floor)
        model = (build_raw_sat(*scaler,q,ablation) if control is None else WaveformControl(*scaler,**control)).cuda()
    optimizer = torch.optim.Adam(model.parameters(),lr=budget['learning_rate'],fused=True,capturable=True)
    params = tuple(model.parameters())
    rng = np.random.default_rng(seed)
    n, extra = divmod(budget['batch_size'],len(speeds))
    offsets = np.cumsum([0]+[len(train[s]['y']) for s in speeds[:-1]])
    draws = np.stack([
        np.concatenate([rng.choice(pools[s],size=n+((i-step)%len(speeds)<extra),replace=True)+offset
                        for i,(s,offset) in enumerate(zip(speeds,offsets))])
        for step in range(1,steps+1)])

    def tensors(trials, selected):
        signals = [trials[s]['x'] if mlp else waveform(trials[s]['x']) for s in selected]
        return (torch.as_tensor(np.concatenate(signals),dtype=torch.float32,device='cuda'),
                torch.as_tensor(np.concatenate([trials[s]['y'] for s in selected]),dtype=torch.float32,device='cuda'))
    x,y = tensors(train,speeds)
    vx,vy = tensors(valid,speeds)
    trial_objective, loss_metadata = None, None
    signed = trial_loss is not None and trial_loss['name'] in GTCA_LOSSES
    if trial_loss is not None:
        # GTCA-Net uses signed errors. Elbow-EMG-IMU uses squared errors for RawSAT.
        if not signed and trial_loss['name'] != 'scale_normalized_mse':
            raise ValueError(f"Unsupported mixed-speed loss: {trial_loss['name']}")
        prepare = prepare_structured_loss if signed else prepare_trial_loss
        trial_objective, loss_metadata = prepare(trial_loss, model, x, y, train, pools, speeds, q, None)
    counts = [len(valid[s]['y']) for s in speeds]
    indices = torch.as_tensor(draws,dtype=torch.long,device='cuda')
    static_idx = indices[0].clone()

    def update():
        optimizer.zero_grad(set_to_none=True)
        error = model(x[static_idx]).reshape(-1)-y[static_idx]
        physical = error.square().mean()
        scaled = error / q
        if trial_objective is None:
            loss = scaled.square().mean()
        else:
            loss = trial_objective(scaled if signed else scaled.square(), static_idx)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params,budget['gradient_clip'])
        optimizer.step()
        return torch.stack((physical.detach(),norm,loss.detach()))

    graph = torch.cuda.CUDAGraph() if steps>3 else None
    stream = torch.cuda.Stream() if graph is not None else None
    history, best, trace = [], None, []
    started = perf_counter()
    for i in range(steps):
        model.train()
        static_idx.copy_(indices[i])
        if graph is not None and i<3:
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                stat = update()
            torch.cuda.current_stream().wait_stream(stream)
        elif graph is not None and i==3:
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.graph(graph):
                stat = update()
            graph.replay()
        elif graph is not None:
            graph.replay()
        else:
            stat = update()
        trace.append(stat.clone() if graph is not None else stat)
        step = i+1
        if step%budget['validation_interval'] and step!=steps:
            continue
        model.eval()
        with torch.no_grad():
            err = torch.cat([model(v).reshape(-1) for v in vx.split(256)])-vy
            scores = [v.square().mean().item() for v in err.split(counts)]
        score = float(np.mean(scores))
        segment = torch.stack(trace).cpu().numpy()
        trace.clear()
        if not np.isfinite(segment).all() or not np.isfinite(scores).all():
            raise RuntimeError(f'Nonfinite training or validation at step {step}')
        history.append(dict(seed=seed,step=step,validation_mse_rad_s_squared=score,
            training_batch_mse_rad_s_squared=float(segment[:,0].mean()),gradient_norm=float(segment[:,1].mean()),
            train_objective=float(segment[:,2].mean()),
            clip_fraction=float((segment[:,1]>budget['gradient_clip']).mean()),
            **{f'validation_{speed}_mse':score for speed,score in zip(speeds,scores)}))
        if best is None or score<best['validation_mse_rad_s_squared']:
            best = dict(selected_step=step,validation_mse_rad_s_squared=score,
                        state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
        if ('patience_updates' in budget and step>=budget['minimum_updates']
                and step-best['selected_step']>=budget['patience_updates']):
            break
    if loss_metadata is not None:
        best['trial_loss_parameters'] = loss_metadata
    return dict(**best,seed=seed,steps=step,schedule_sha256=array_hash(draws[:step]),seconds=perf_counter()-started,
                parameters=sum(p.numel() for p in params)),history


def train_job(run, data_file, job, spec, config, reference, *, steps=None):
    subject, condition, seed = job
    speeds = config['training_speeds']
    folder = run/'fits'/subject/condition/f'seed_{seed}'
    if (folder/'result.json').exists():
        done = read_json(folder/'result.json')
        assert all(sha256(folder/f)==h for f,h in done['files'].items())
        return job,done
    with np.load(data_file) as data:
        train, valid = ({s:{'x':data[f'{split}_{s}_x'],'y':data[f'{split}_{s}_y']} for s in speeds}
                        for split in ('train','validation'))
    if 'schedule_reference' in reference:
        # The supplementary subject has paired batch schedules, no old TD checkpoint.
        pools = select_pools(train, config, seed)
    else:
        checkpoint = Path(reference['run'])/'model.pt'
        assert sha256(checkpoint)==reference['model_sha256']
        archived = torch.load(checkpoint,map_location='cpu',weights_only=True)['models']
        pools = next(entry['pools'] for entry in archived if entry['seed']==seed)
    trial_loss = spec.get('trial_loss') if condition=='mixed' else None
    result,history = fit(train,valid,config,seed,spec['variance_floor_uv2'],pools,
                         steps=steps,control=spec.get('control'),ablation=spec.get('ablation'),trial_loss=trial_loss)
    result['loss'] = trial_loss['name'] if trial_loss is not None else 'MSE'
    source = reference.get('schedule_reference', spec.get('mse_reference'))
    if source and steps is None:
        mse = configured_path(source)/'fits'/subject/condition/f'seed_{seed}'/'result.json'
        reference_fit = read_json(mse)
        assert reference_fit['steps']==result['steps'] and reference_fit['schedule_sha256']==result['schedule_sha256']
        result['mse_reference_fit_sha256'] = sha256(mse)
    torch.cuda.empty_cache()
    folder.mkdir(parents=True,exist_ok=True)
    model = result.pop('state_dict')
    torch.save(model,folder/'equal.pt')
    write_csv(folder/'training.csv',history)
    result['files'] = {f:sha256(folder/f) for f in ('equal.pt','training.csv')}
    write_json(folder/'result.json',result)
    return job,result


def cache_training(path, dataset_path, data):
    for subject in data['subjects']:
        values = {}
        for speed in SPEEDS:
            trials = load_trial_inputs(dataset_path, data, subject, speed, ('train', 'validation'))
            for split,trial in trials.items():
                values[f'{split}_{speed}_x'] = trial['Raw'].astype(np.float32)
                values[f'{split}_{speed}_y'] = trial['y']
        np.savez(path/f'{subject}.npz',**values)


def held_out(run, dataset_path, data, conditions, seeds, *, model_label='RawSAT', control=None,
             ablation=None, reused_fits=None):
    all_scores, all_predictions, all_means = [], [], []
    if control is not None:
        net = WaveformControl([0.,0.],[1.,1.],**control)
    else:
        net = build_raw_sat([0.,0.],[1.,1.],1.,ablation)
    net.eval().cuda()

    @torch.no_grad()
    def predict(entry, signal):
        net.load_state_dict(entry['state_dict'])
        samples = torch.as_tensor(waveform(signal), dtype=torch.float32, device='cuda')
        return torch.cat([net(x)[:,0] for x in samples.split(256)]).cpu().numpy()

    for subject in data['subjects']:
        test = {s:load_trial_inputs(dataset_path,data,subject,s,('test',))['test'] for s in SPEEDS}
        for trial in test.values():
            trial['x'] = trial.pop('Raw')
        for condition in conditions:
            models = []
            for seed in seeds:
                source = (reused_fits or {}).get((subject,condition,seed),run)
                path = source/'fits'/subject/condition/f'seed_{seed}'/'equal.pt'
                state = torch.load(path, map_location='cpu', weights_only=True)
                models.append(dict(seed=seed,state_dict=state))
            scores,predictions,means,_ = _score(subject,condition,dict(models=models),test,
                                               data['speed_bins'][subject],predictor=predict)
            all_scores.extend(scores)
            all_predictions.extend(predictions)
            all_means.extend(means)
    matrix = _matrix(all_means)
    metrics = ('rmse','nrmse','error_std','error_difference_rms','relative_error_difference_rms')
    stratified = []
    for group in BINS:
        rows = [r for r in all_means if r['condition']=='mixed' and r['test_speed']=='pooled' and r['speed_bin']==group]
        assert len(rows)==len(data['subjects'])
        stratified.append({'speed_bin':group,**{k:(float(np.mean(values)) if
            (values:=[r[k] for r in rows if r[k] is not None]) else None) for k in metrics}})
    assert len(matrix)==12 and all((r['rmse'] is not None)==(r['condition'] in conditions) for r in matrix)
    for name, rows in [('subject_metrics',all_scores),('subject_seed_means',all_means),
                        ('h1_performance_matrices',matrix),('h2_speed_bins',stratified)]:
        write_csv(run/f'{name}.csv',rows)
    with gzip.open(run/'test_predictions.csv.gz','wt',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(all_predictions[0]))
        writer.writeheader()
        writer.writerows(all_predictions)
    if ablation is None and len(conditions)==4:
        directory = ROOT/'docs/report/figures'/run.name
        directory.mkdir(parents=True,exist_ok=True)
        plot_performance_matrices(directory/'h1_performance_matrices.png',model_label,matrix,
                                  participant_count=len(data['subjects']))


def study(run_id, workers, *, check=False, config=CONFIG, waveform_model=None, legacy_11=False):
    """Run the four-condition RawSAT or waveform baseline matrix."""
    spec = read_json(config)
    sources = [config, ROOT/'scripts/ultra_speed_raw_sat.py']
    sources.extend(Path(__file__).with_name(name) for name in (
        '__init__.py', 'raw_sat_study.py', 'raw_sat.py', 'raw_ablation.py', 'additional_models.py',
        'extended_evaluation.py', 'evaluation.py', 'training.py', 'data.py'))
    if waveform_model is not None:
        control_source = config.parent/'experiments/training_speed/mixed'/f'{waveform_model}.json'
        spec['control'] = dict(model=waveform_model, network=read_json(control_source)['network'])
        spec['method_version'] = f'{waveform_model}_shared_timing_matrix_v1'
        sources.extend((control_source, Path(__file__).with_name('raw_waveform_controls.py'),
                        Path(__file__).with_name('control_models.py'), ROOT/'src/motion_decoding/models.py'))
    baseline = configured_path(spec['baseline_study'])
    dataset_path, data, configs = baseline_context(baseline)
    jobs = read_json(baseline)['jobs']
    conditions, seeds = spec['conditions'], spec['seeds']
    assert conditions == [*SPEEDS, 'mixed'] and data['subjects'] == LEGACY_SUBJECTS
    assert all(set(seeds) <= set(configs[c]['training']['seeds'])
               and configs[c]['training']['updates'] == 5000 for c in conditions)
    if 'mse_reference' in spec:
        reference = read_json(configured_path(spec['mse_reference'])/'manifest.json')
        assert reference['status'] == 'evaluated' and reference['identity']['dataset_sha256'] == sha256(dataset_path)
        assert data['subjects'] == reference['subjects'][:len(data['subjects'])]
        assert set(seeds) <= set(reference['seeds'])
        assert all(reference['training_configs'][c] == configs[c] for c in conditions)

    identity = dict(config=spec, dataset_sha256=sha256(dataset_path), baseline_sha256=sha256(baseline),
                    code={p.relative_to(ROOT).as_posix(): sha256(p) for p in sources})
    if not legacy_11:
        dataset_path, data, _ = waveform_cohort(data, jobs, identity)
    run = configured_path(spec['output_root'])/run_id
    planned = list(product(data['subjects'], conditions, seeds))
    with TemporaryDirectory(prefix='raw_sat_matrix_') as tmp:
        cache = Path(tmp)
        cache_training(cache, dataset_path, data)
        person = data['subjects'][0] if legacy_11 else 'P05'
        print(f"{len(data['subjects'])} subjects, {len(planned)} fits", flush=True)
        for condition in ('slow', 'mixed'):
            job = (person, condition, 0)
            _, result = train_job(cache, cache/f'{person}.npz', job, spec, configs[condition],
                                  jobs[f'{person}/{condition}'], steps=55)
            print('Smoke', job, result, flush=True)
        if check:
            return

        manifest_file = run/'manifest.json'
        if manifest_file.exists():
            existing = read_json(manifest_file)
            if existing['identity'] != identity or existing['status'] == 'evaluated':
                raise ValueError('Use a new run ID for a changed protocol or a completed study')
        else:
            run.mkdir(parents=True)
        manifest = dict(identity=identity, subjects=data['subjects'], seeds=seeds,
                        training_configs={c: configs[c] for c in conditions}, dataset_manifest=str(dataset_path),
                        planned_fits=len(planned), workers=workers, torch=str(torch.__version__),
                        device=torch.cuda.get_device_name(), optimizer='Adam (fused CUDA)', status='training',
                        loss_parameters={}, selection='unweighted physical validation MSE')
        write_json(manifest_file, manifest)
        completed = 0
        wave_size = 8 * workers
        for start in range(0, len(planned), wave_size):
            with ProcessPoolExecutor(max_workers=workers) as executor:
                tasks = [executor.submit(train_job, run, cache/f'{p}.npz', (p, c, s), spec, configs[c], jobs[f'{p}/{c}'])
                         for p, c, s in planned[start:start+wave_size]]
                for future in as_completed(tasks):
                    job, result = future.result()
                    completed += 1
                    print(f'{completed}/{len(planned)}', *job, f"{result['seconds']:.1f}s", flush=True)

    manifest['status'] = 'evaluating'
    write_json(manifest_file, manifest)
    labels = {'cnn': 'CNN (waveform)', 'cnn_deep': 'CNN-Deep (waveform)',
              'cnn_expand': 'CNN-Expand (waveform)', 'cnn_lstm': 'CNN-LSTM (waveform)'}
    held_out(run, dataset_path, data, conditions, seeds, model_label=labels.get(waveform_model, 'RawSAT'),
             control=spec.get('control'))
    manifest.update(status='evaluated', evaluation_files={
        p.name: sha256(p) for p in run.iterdir() if p.is_file() and p != manifest_file})
    write_json(manifest_file, manifest)
