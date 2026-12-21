"""Train and score RawSAT on the original ULTra report matrix domain."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.preprocessing.emg import sha256
from .additional_models import load_model_features
from .data import ROOT, SPEEDS, configured_path, read_json, write_json
from .evaluation import BINS, write_csv
from .extended_evaluation import _matrix, _score, plot_performance_matrices
from .moe import isal_b_weights
from .raw_ablation import baseline_context, load_trial_inputs, raw_scaler
from .raw_sat import RawSAT, TDSAT, build_raw_sat
from .raw_waveform_controls import WaveformControl
from .structured_trial_losses import STRUCTURED_LOSSES, prepare_structured_loss, sample_slow_snippets
from .training import SpeedMLP, balanced_scaler, select_pools
from .trial_losses import prepare_trial_loss
from .window_common import array_hash


CONFIG = ROOT/'configs/ultra_speed_decoding/raw_sat_matrix.json'


def waveform(blocked):
    return np.ascontiguousarray(blocked.transpose(0, 2, 3, 1).reshape(-1, 2, RawSAT.samples))


def fit(train, valid, cfg, seed, variance_floor, expected_pools, *, steps=None, l4=None,
        td_scaler=None, control=None, ablation=None, trial_loss=None, objective_reference=None,
        mlp=False):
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
    elif td_scaler is None:
        scaler = raw_scaler(train,pools,variance_floor)
        model = (build_raw_sat(*scaler,q,ablation) if control is None else WaveformControl(*scaler,**control)).cuda()
    else:
        model = TDSAT(*td_scaler,q).cuda()
    optimizer = torch.optim.Adam(model.parameters(),lr=budget['learning_rate'],fused=True,capturable=True)
    params = tuple(model.parameters())
    rng = np.random.default_rng(seed)
    n, extra = divmod(budget['batch_size'],len(speeds))
    offsets = np.cumsum([0]+[len(train[s]['y']) for s in speeds[:-1]])
    draws = np.stack([
        np.concatenate([rng.choice(pools[s],size=n+((i-step)%len(speeds)<extra),replace=True)+offset
                        for i,(s,offset) in enumerate(zip(speeds,offsets))])
        for step in range(1,steps+1)])
    snippets = trial_loss.get('snippets') if trial_loss else None
    window_schedule = None
    if snippets is not None:
        if speeds[0]!='slow' or snippets['count']*snippets['windows']>n:
            raise ValueError('Slow snippets must fit the original Slow batch slots')
        window_schedule = array_hash(draws)
        draws = sample_slow_snippets(draws,train['slow'],pools['slow'],seed,snippets)
    def tensors(trials, selected):
        signals = [trials[s]['x'] if mlp or td_scaler is not None else waveform(trials[s]['x']) for s in selected]
        return (torch.as_tensor(np.concatenate(signals),dtype=torch.float32,device='cuda'),
                torch.as_tensor(np.concatenate([trials[s]['y'] for s in selected]),dtype=torch.float32,device='cuda'))
    x,y = tensors(train,speeds)
    vx,vy = tensors(valid,speeds)
    weights = None
    trial_objective, loss_metadata = None, None
    structured = trial_loss is not None and trial_loss['name'] in STRUCTURED_LOSSES
    if structured:
        trial_objective,loss_metadata = prepare_structured_loss(
            trial_loss,model,x,y,train,pools,speeds,q,objective_reference)
    elif trial_loss is not None:
        trial_objective,loss_metadata = prepare_trial_loss(
            trial_loss,model,x,y,train,pools,speeds,q,objective_reference)
    if l4 is not None:
        targets = np.concatenate([train[s]['y'] for s in speeds]).astype(np.float32)
        values = isal_b_weights(targets,l4['near_stationary_rad_s'],l4['low_upper_rad_s'],l4['alpha'])
        weights = torch.as_tensor(values,device=y.device,dtype=y.dtype)
    counts = [len(valid[s]['y']) for s in speeds]
    indices = torch.as_tensor(draws,dtype=torch.long,device='cuda')
    static_idx = indices[0].clone()

    def update():
        optimizer.zero_grad(set_to_none=True)
        error = model(x[static_idx]).reshape(-1)-y[static_idx]
        physical = error.square().mean()
        terms = (error/q).square()
        if structured:
            loss = trial_objective(error/q,static_idx)
        elif trial_objective is not None:
            loss = trial_objective(terms,static_idx)
        elif weights is None:
            loss = terms.mean()
        else:
            batch_weights = weights[static_idx]
            loss = (terms*batch_weights).sum()/batch_weights.sum()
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
    if window_schedule is not None:
        best['unmodified_window_schedule_sha256'] = window_schedule
    return dict(**best,seed=seed,steps=step,schedule_sha256=array_hash(draws[:step]),seconds=perf_counter()-started,
                parameters=sum(p.numel() for p in params)),history


def train_job(run, data_file, job, spec, config, reference, *, steps=None, l4=None):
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
        if 'train_slow_cycle' in data and 'slow' in speeds:
            train['slow'].update(cycle=data['train_slow_cycle'],time=data['train_slow_time'])
    checkpoint = Path(reference['run'])/'model.pt'
    assert sha256(checkpoint)==reference['model_sha256']
    archived = torch.load(checkpoint,map_location='cpu',weights_only=True)['models']
    entry = next(entry for entry in archived if entry['seed']==seed)
    state = entry['state_dict']
    td_scaler = (state['x_mean'],state['x_scale']) if spec.get('representation')=='TD' else None
    trial_loss = spec.get('trial_loss') if condition=='mixed' else None
    objective_reference = None
    if trial_loss is not None and trial_loss['name'] in ('guarded_slow_mse','relative_risk','slow_distillation'):
        source = configured_path(spec['objective_reference'])
        reference_condition = 'slow' if trial_loss['name']=='slow_distillation' else condition
        part = Path('fits')/subject/reference_condition/f'seed_{seed}'
        paired_folder = locate_archived_fit(source,read_json(source/'manifest.json'),part)/part
        paired = read_json(paired_folder/'result.json')
        paired_weights = paired_folder/'equal.pt'
        assert sha256(paired_weights)==paired['files']['equal.pt']
        objective_reference = torch.load(paired_weights,map_location='cpu',weights_only=True)
    result,history = fit(train,valid,config,seed,spec['variance_floor_uv2'],entry['pools'],
                         steps=steps,l4=l4,td_scaler=td_scaler,control=spec.get('control'),
                         ablation=spec.get('ablation'),trial_loss=trial_loss,objective_reference=objective_reference)
    result['loss'] = trial_loss['name'] if trial_loss is not None else ('L4' if l4 is not None else 'MSE')
    if objective_reference is not None:
        result['objective_reference_fit_sha256'] = sha256(paired_folder/'result.json')
    if td_scaler is not None:
        result.update(representation='TD',scaler_checkpoint_sha256=reference['model_sha256'])
    if 'mse_reference' in spec and steps is None:
        mse = configured_path(spec['mse_reference'])/'fits'/subject/condition/f'seed_{seed}'/'result.json'
        reference_fit = read_json(mse)
        original_schedule = result.get('unmodified_window_schedule_sha256',result['schedule_sha256'])
        assert reference_fit['steps']==result['steps'] and reference_fit['schedule_sha256']==original_schedule
        result['mse_reference_fit_sha256'] = sha256(mse)
    if l4 is not None:
        result['loss_parameters'] = l4
    torch.cuda.empty_cache()
    folder.mkdir(parents=True,exist_ok=True)
    model = result.pop('state_dict')
    torch.save(model,folder/'equal.pt')
    write_csv(folder/'training.csv',history)
    result['files'] = {f:sha256(folder/f) for f in ('equal.pt','training.csv')}
    write_json(folder/'result.json',result)
    return job,result


def cache_training(path, dataset_path, data, *, td_config=None, slow_cycles=False):
    for subject in data['subjects']:
        values = {}
        for speed in SPEEDS:
            splits = ('train','validation')
            trials = (load_trial_inputs(dataset_path,data,subject,speed,splits) if td_config is None else
                      {part:load_model_features(dataset_path,data,subject,speed,part,td_config) for part in splits})
            for split,trial in trials.items():
                values[f'{split}_{speed}_x'] = trial['Raw' if td_config is None else 'x'].astype(np.float32)
                values[f'{split}_{speed}_y'] = trial['y']
                if slow_cycles and split=='train' and speed=='slow':
                    boundaries = data['scope'][subject][speed]['splits'][split]['cycle_boundaries_seconds']
                    cycle = np.searchsorted(boundaries,trial['time']+1e-8,side='right')-1
                    if np.any((cycle < 0) | (cycle >= len(boundaries)-1)):
                        raise ValueError(f'Training windows cross the frozen Slow split for {subject}')
                    values['train_slow_cycle'] = cycle
                    values['train_slow_time'] = trial['time']
        np.savez(path/f'{subject}.npz',**values)


def held_out(run, dataset_path, data, conditions, seeds, *, model_label='RawSAT', td_config=None, control=None,
             ablation=None, reused_fits=None, load_state=None):
    all_scores, all_predictions, all_means = [], [], []
    if td_config is not None:
        net = TDSAT([0.]*6,[1.]*6)
    elif control is not None:
        net = WaveformControl([0.,0.],[1.,1.],**control)
    else:
        net = build_raw_sat([0.,0.],[1.,1.],1.,ablation)
    net.eval().cuda()

    @torch.no_grad()
    def predict(entry, signal):
        net.load_state_dict(entry['state_dict'])
        samples = torch.as_tensor(waveform(signal) if td_config is None else signal,dtype=torch.float32,device='cuda')
        return torch.cat([net(x)[:,0] for x in samples.split(256)]).cpu().numpy()

    for subject in data['subjects']:
        if td_config is None:
            test = {s:load_trial_inputs(dataset_path,data,subject,s,('test',))['test'] for s in SPEEDS}
            for trial in test.values():
                trial['x'] = trial.pop('Raw')
        else:
            test = {s:load_model_features(dataset_path,data,subject,s,'test',td_config) for s in SPEEDS}
        for condition in conditions:
            models = []
            for seed in seeds:
                source = (reused_fits or {}).get((subject,condition,seed),run)
                path = source/'fits'/subject/condition/f'seed_{seed}'/'equal.pt'
                state = (torch.load(path,map_location='cpu',weights_only=True) if load_state is None else
                         load_state(subject,condition,seed))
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
    import gzip
    import csv
    with gzip.open(run/'test_predictions.csv.gz','wt',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(all_predictions[0]))
        writer.writeheader()
        writer.writerows(all_predictions)
    if ablation is None and len(conditions)==4:
        directory = ROOT/'docs/report/figures'/run.name
        directory.mkdir(parents=True,exist_ok=True)
        plot_performance_matrices(directory/'h1_performance_matrices.png',model_label,matrix)


def locate_archived_fit(source, manifest, part):
    """Resolve a linked fit and verify the receipt recorded by its source run."""
    identity = manifest['identity']
    references = list(identity.get('reused_fits', {}).values())
    if 'reused_pilot' in identity:
        references.append(identity['reused_pilot'])
    for ref in references:
        digest = ref['fit_receipts'].get(part.as_posix())
        if digest is not None:
            archived = Path(ref.get('fit_sources', {}).get(part.as_posix(),ref['source']))
            assert sha256(archived/part/'result.json')==digest
            return archived
    return source


def pilot_fits(spec, dataset_path, baseline, configs, planned):
    references = spec.get('pilot_references')
    if references is None:
        return {}, None
    source = configured_path(references[spec['ablation']])
    source_file = source/'manifest.json'
    manifest = read_json(source_file)
    identity = manifest['identity']
    original_spec = identity['config']
    assert manifest['status']=='evaluated' and identity['dataset_sha256']==sha256(dataset_path)
    assert identity['baseline_sha256']==sha256(baseline)
    assert original_spec['method_version'] in ('raw_sat_component_pilot_v1','raw_sat_component_full_v1')
    assert all(original_spec[k]==spec[k] for k in ('ablation','conditions','mse_reference','variance_floor_uv2'))
    assert set(manifest['seeds'])<=set(spec['seeds'])
    assert all(manifest['training_configs'][c]==configs[c] for c in spec['conditions'])
    reused, receipts, fit_sources = {}, {}, {}
    reference = configured_path(spec['mse_reference'])
    for person, condition, seed in planned:
        if person not in manifest['subjects'] or seed not in manifest['seeds']:
            continue
        part = Path('fits')/person/condition/f'seed_{seed}'
        fit_source = locate_archived_fit(source,manifest,part)
        receipt = fit_source/part/'result.json'
        result = read_json(receipt)
        mse = reference/part/'result.json'
        assert result['mse_reference_fit_sha256']==sha256(mse)
        assert result['schedule_sha256']==read_json(mse)['schedule_sha256'] and result['steps']==5000
        assert all(sha256(fit_source/part/name)==digest for name,digest in result['files'].items())
        reused[person,condition,seed] = fit_source
        if fit_source!=source:
            fit_sources[part.as_posix()] = str(fit_source)
        receipts[part.as_posix()] = sha256(receipt)
    assert len(reused)==manifest['planned_fits']
    provenance = dict(source=str(source),manifest_sha256=sha256(source_file),fit_receipts=receipts)
    if fit_sources:
        provenance['fit_sources'] = fit_sources
    return reused,provenance


def normalized_matrix_fits(spec, dataset_path, baseline, configs, planned):
    """Reuse equivalent single-speed MSE fits and the verified mixed loss pilot."""
    raw_mse = configured_path(spec['mse_reference'])
    single = configured_path(spec.get('single_loss_reference',spec['mse_reference']))
    mixed = configured_path(spec['mixed_loss_reference'])
    sources = {}
    for kind,source in (('single',single),('mixed',mixed)):
        path = source/'manifest.json'
        manifest = read_json(path)
        identity = manifest['identity']
        assert manifest['status']=='evaluated' and identity['dataset_sha256']==sha256(dataset_path)
        assert identity['baseline_sha256']==sha256(baseline)
        assert manifest['subjects']==list(dict.fromkeys(p for p,_,_ in planned))
        conditions = [c for c in spec['conditions'] if c!='mixed'] if kind=='single' else ('mixed',)
        assert all(manifest['training_configs'][c]==configs[c] for c in conditions)
        if kind=='mixed':
            saved = identity['config']
            assert all(saved[k]==spec[k] for k in ('trial_loss','trial_model','mse_reference','variance_floor_uv2'))
            assert saved.get('ablation')==spec.get('ablation')
        else:
            saved = identity['config']
            assert saved.get('ablation')==spec.get('ablation')
            assert not {'loss','trial_loss','control','representation'}.intersection(saved)
            assert saved['variance_floor_uv2']==spec['variance_floor_uv2']
        sources[kind] = (source,manifest,dict(source=str(source),manifest_sha256=sha256(path),fit_receipts={}))
    reused = {}
    for person,condition,seed in planned:
        kind = 'mixed' if condition=='mixed' else 'single'
        source,manifest,provenance = sources[kind]
        if seed not in manifest['seeds']:
            continue
        part = Path('fits')/person/condition/f'seed_{seed}'
        fit_source = locate_archived_fit(source,manifest,part)
        receipt = fit_source/part/'result.json'
        result = read_json(receipt)
        assert result['steps']==configs[condition]['training']['updates']
        assert all(sha256(fit_source/part/name)==digest for name,digest in result['files'].items())
        if kind=='mixed':
            raw_ref = raw_mse/part/'result.json'
            assert result['loss']==spec['trial_loss']['name']
            assert result['mse_reference_fit_sha256']==sha256(raw_ref)
            assert result['schedule_sha256']==read_json(raw_ref)['schedule_sha256']
        else:
            assert result.get('loss','MSE')=='MSE'
        reused[person,condition,seed] = fit_source
        if fit_source!=source:
            provenance.setdefault('fit_sources',{})[part.as_posix()] = str(fit_source)
        provenance['fit_receipts'][part.as_posix()] = sha256(receipt)
    _, mixed_manifest, mixed_provenance = sources['mixed']
    expected_mixed = len(mixed_manifest['subjects'])*len(mixed_manifest['seeds'])
    assert len(mixed_provenance['fit_receipts'])==expected_mixed
    assert all(job in reused for job in planned if job[1] in SPEEDS)
    return reused,{k:v for k,(_,_,v) in sources.items()}


def study(run_id, workers, *, check=False, config=CONFIG, waveform_model=None, ablation=None,
          trial_model=None, trial_loss_name=None):
    from tempfile import TemporaryDirectory
    spec = read_json(config)
    if trial_loss_name is not None:
        loss_choices = spec.pop('trial_losses')
        reference_runs = spec.pop('objective_references')
        spec['trial_loss'] = {'name':trial_loss_name,**loss_choices[trial_loss_name]}
        spec['objective_reference'] = reference_runs[trial_model]
        spec['trial_model'] = trial_model
        if trial_model=='cnn_lstm':
            waveform_model = 'cnn_lstm'
        elif trial_model=='inception_lstm_5':
            ablation = 'cnn_lstm_encoder_5_tokens'
    if ablation is not None:
        spec['ablation'] = ablation
    control_source = None
    if waveform_model is not None:
        control_source = config.parent/'experiments/training_speed/mixed'/f'{waveform_model}.json'
        spec['control'] = dict(model=waveform_model, network=read_json(control_source)['network'])
        if trial_loss_name is None:
            spec['method_version'] = f'{waveform_model}_shared_timing_matrix_v1'
    baseline = configured_path(spec['baseline_study'])
    dataset_path,data,configs = baseline_context(baseline)
    original = read_json(baseline)
    conditions,seeds = spec['conditions'],spec['seeds']
    full_normalized = 'mixed_loss_reference' in spec
    if full_normalized:
        assert trial_loss_name=='scale_normalized_mse' and trial_model=='raw_sat'
        expected_conditions = ['slow','mixed'] if ablation=='single_scale' else [*SPEEDS,'mixed']
        assert conditions==expected_conditions and len(data['subjects'])==11 and seeds==list(range(5))
    elif trial_loss_name is not None and ablation is not None and 'slow' in conditions:
        assert trial_loss_name=='scale_normalized_mse' and trial_model=='raw_sat'
        assert conditions==['slow','mixed'] and len(data['subjects'])==11
    elif trial_loss_name is not None:
        assert conditions==['mixed'] and len(data['subjects'])==11
    elif ablation is not None:
        assert conditions==['slow','mixed']
        if 'first_subjects' in spec:
            data = {**data, 'subjects': data['subjects'][:spec['first_subjects']]}
    else:
        assert conditions==[*SPEEDS,'mixed'] and len(data['subjects'])==11
    assert all(set(seeds)<=set(configs[c]['training']['seeds'])
               and configs[c]['training']['updates']==5000 for c in conditions)
    root = configured_path(spec['output_root'])
    run = root/run_id
    planned = list(product(data['subjects'],conditions,seeds))
    td_config = configs['mixed'] if spec.get('representation')=='TD' else None
    l4 = {}
    if 'loss' in spec:
        assert spec['loss']==dict(name='L4',alpha=2,reduction='weighted_mean',
                                  threshold_source='frozen_subject_training_speed_bins')
        l4 = {p:{**{k:data['speed_bins'][p][k] for k in ('near_stationary_rad_s','low_upper_rad_s')},
                 'alpha':spec['loss']['alpha']} for p in data['subjects']}
    if 'mse_reference' in spec:
        mse_manifest = read_json(configured_path(spec['mse_reference'])/'manifest.json')
        assert mse_manifest['status']=='evaluated' and mse_manifest['identity']['dataset_sha256']==sha256(dataset_path)
        assert data['subjects']==mse_manifest['subjects'][:len(data['subjects'])]
        assert set(seeds)<=set(mse_manifest['seeds'])
        assert all(mse_manifest['training_configs'][c]==configs[c] for c in conditions)
    if trial_loss_name is not None:
        objective_manifest_file = configured_path(spec['objective_reference'])/'manifest.json'
        objective_manifest = read_json(objective_manifest_file)
        assert objective_manifest['status']=='evaluated'
        assert objective_manifest['identity']['dataset_sha256']==sha256(dataset_path)
        assert objective_manifest['subjects']==data['subjects'] and set(seeds)<=set(objective_manifest['seeds'])
        assert objective_manifest['training_configs']['mixed']==configs['mixed']
    if full_normalized:
        reused_fits, provenance = normalized_matrix_fits(spec,dataset_path,baseline,configs,planned)
    else:
        reused_fits, provenance = pilot_fits(spec,dataset_path,baseline,configs,planned)
    pending = [job for job in planned if job not in reused_fits]
    with TemporaryDirectory(prefix='raw_sat_matrix_') as tmp:
        cache = Path(tmp)
        loss_settings = spec.get('trial_loss',{})
        cache_training(cache,dataset_path,data,td_config=td_config,slow_cycles='snippets' in loss_settings)
        person = data['subjects'][0]
        for condition in ('slow','mixed') if 'slow' in conditions and not full_normalized else ('mixed',):
            job = (person,condition,0)
            _, result = train_job(cache,cache/f'{person}.npz',job,spec,configs[condition],
                                  original['jobs'][f'{person}/{condition}'],steps=55,l4=l4.get(person))
            print('Smoke',job,result,flush=True)
        if check:
            return
        run.mkdir(parents=True,exist_ok=True)
        manifest_file = run/'manifest.json'
        paths = [config,*[Path(__file__).with_name(name) for name in ('raw_sat_study.py','raw_sat.py',
            'raw_ablation.py','additional_models.py','extended_evaluation.py','evaluation.py','moe.py')]]
        if control_source is not None:
            paths.extend((control_source, Path(__file__).with_name('raw_waveform_controls.py'),
                          Path(__file__).with_name('control_models.py'), ROOT/'src/motion_decoding/models.py'))
        if trial_loss_name is not None:
            paths.append(Path(__file__).with_name('trial_losses.py'))
        if loss_settings.get('name') in STRUCTURED_LOSSES or 'snippets' in loss_settings:
            paths.append(Path(__file__).with_name('structured_trial_losses.py'))
        identity = dict(config=spec,dataset_sha256=sha256(dataset_path),baseline_sha256=sha256(baseline),
            code={p.relative_to(ROOT).as_posix():sha256(p) for p in paths})
        if trial_loss_name is not None:
            identity['objective_reference_sha256'] = sha256(objective_manifest_file)
        if provenance is not None:
            identity['reused_fits' if full_normalized else 'reused_pilot'] = provenance
        if manifest_file.exists():
            existing = read_json(manifest_file)
            assert existing['identity']==identity and existing['status']!='evaluated'
        manifest = dict(identity=identity,subjects=data['subjects'],seeds=seeds,training_configs={c:configs[c] for c in conditions},
            dataset_manifest=str(dataset_path),planned_fits=len(planned),workers=workers,torch=str(torch.__version__),
            device=torch.cuda.get_device_name(),optimizer='Adam (fused CUDA)',status='training',
            loss_parameters=l4,selection='unweighted physical validation MSE')
        write_json(manifest_file,manifest)
        completed = len(reused_fits)
        if reused_fits:
            print(f'Reused {completed}/{len(planned)} verified fits',flush=True)
        wave_size = 8*workers
        for start in range(0,len(pending),wave_size):
            with ProcessPoolExecutor(max_workers=workers) as executor:
                tasks = [executor.submit(train_job,run,cache/f'{p}.npz',(p,c,s),spec,configs[c],
                                         original['jobs'][f'{p}/{c}'],l4=l4.get(p))
                         for p,c,s in pending[start:start+wave_size]]
                for future in as_completed(tasks):
                    job,result = future.result()
                    completed += 1
                    print(f'{completed}/{len(planned)}',*job,f"{result['seconds']:.1f}s",flush=True)
    manifest['status'] = 'evaluating'
    write_json(manifest_file,manifest)
    labels = {'cnn':'CNN (waveform)', 'cnn_deep':'CNN-Deep (waveform)',
              'cnn_expand':'CNN-Expand (waveform)', 'cnn_lstm':'CNN-LSTM (waveform)'}
    label = labels.get(waveform_model, 'TD-SAT' if td_config is not None else 'RawSAT')
    if full_normalized:
        label = 'RawSAT + scale-normalized MSE'
    held_out(run,dataset_path,data,conditions,seeds,model_label=label+' + L4' if l4 else label,
             td_config=td_config,control=spec.get('control'),ablation=ablation,reused_fits=reused_fits)
    manifest.update(status='evaluated',evaluation_files={p.name:sha256(p) for p in run.iterdir() if p.is_file() and p!=manifest_file})
    write_json(manifest_file,manifest)
