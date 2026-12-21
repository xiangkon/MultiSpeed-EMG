"""Run the phase-one decoders on repeat-held-out Elbow-EMG-IMU folds."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import numpy as np
import torch

from .elbow_cross_dataset import ROOT, SPEEDS, read_json, prepare, write_json
from .elbow_cross_dataset_training import load_split
from .preprocessing.emg import sha256
from .ultra_speed_decoding.evaluation import write_csv
from .ultra_speed_decoding.raw_sat import RawSAT
from .ultra_speed_decoding.raw_sat_study import fit, waveform
from .ultra_speed_decoding.raw_waveform_controls import WaveformControl
from .ultra_speed_decoding.training import SpeedMLP


MODELS = ('raw_sat', 'cnn_lstm', 'cnn', 'mlp')


def confirm_fold_identity(prepared, archived):
    current, reference = read_json(prepared), read_json(archived)
    for key in ('source_manifest_sha256', 'repetition_index_sha256', 'phase_scope', 'subjects'):
        assert current[key]==reference[key], key
    assert current['artifact_sha256']['window_index.csv']==reference['artifact_sha256']['window_index.csv']
    for relative,digest in reference['artifact_sha256'].items():
        if not relative.endswith('.npz'):
            continue
        source = archived.parent/relative
        assert sha256(source)==digest
        with np.load(source) as before, np.load(prepared.parent/relative) as after:
            for key in before.files:
                np.testing.assert_array_equal(after[key],before[key],err_msg=f'{relative}/{key}')


def input_key(model):
    return 'x' if model=='mlp' else 'waveform'


def fit_one(manifest_path, output, spec, job):
    subject, fold, condition, name, seed = job
    folder = output/'fits'/subject/f'fold_{fold}'/condition/name/f'seed_{seed}'
    receipt = folder/'receipt.json'
    if receipt.exists():
        result = read_json(receipt)
        assert all(sha256(folder/file)==digest for file,digest in result['files'].items())
        return job,result
    manifest = read_json(manifest_path)
    group = manifest['subjects'][subject][fold]
    speeds = manifest['config']['conditions'][condition]
    train, valid = [load_split(manifest_path.parent,manifest,group['files'][role],speeds,input_key(name))
                    for role in ('train','validation')]
    pools = {s:np.arange(len(train[s]['y'])) for s in speeds}
    budget = dict(spec['training'])
    net = {'target_scale_rad_s':spec['target_scale_rad_s']}
    control = None
    if name in spec['networks']:
        control = dict(network=spec['networks'][name],model=name)
    elif name=='mlp':
        net['hidden_sizes'] = [64,32]
        budget['learning_rate'] = spec['mlp_learning_rate']
        budget['gradient_clip'] = float('inf')
    options = dict(training_speeds=speeds,matched_to=None,training=budget,network=net)
    loss = spec['raw_sat_loss'] if name=='raw_sat' and condition=='mixed' else None
    result,history = fit(train,valid,options,seed,spec['variance_floor_uv2'],pools,
                         mlp=name=='mlp',control=control,trial_loss=loss)
    folder.mkdir(parents=True,exist_ok=True)
    torch.save(result.pop('state_dict'),folder/'weights.pt')
    write_csv(folder/'training.csv',history)
    result['loss'] = loss['name'] if loss else 'MSE'
    result['files'] = {file:sha256(folder/file) for file in ('weights.pt','training.csv')}
    write_json(receipt,result)
    return job,result


def evaluate_matrix(output, manifest_path, spec):
    from collections import defaultdict
    from .elbow_cross_dataset_evaluation import concatenate, metrics, read_test

    manifest = read_json(manifest_path)
    nets = {}
    for name in MODELS:
        if name=='raw_sat':
            model = RawSAT([0.,0.],[1.,1.],spec['target_scale_rad_s'])
        elif name=='mlp':
            model = SpeedMLP([0.]*6,[1.]*6,dict(hidden_sizes=[64,32],target_scale_rad_s=spec['target_scale_rad_s']))
        else:
            model = WaveformControl([0.,0.],[1.,1.],spec['networks'][name],name)
        nets[name] = model.eval().cuda()
    grouped = defaultdict(list)
    predictions = []
    with torch.no_grad():
        for subject, folds in manifest['subjects'].items():
            for fold, details in folds.items():
                reference = read_test(manifest_path,manifest,details)
                split = details['files']['test']
                raw = load_split(manifest_path.parent,manifest,split,SPEEDS,'waveform')
                for condition, name, seed in product(manifest['config']['conditions'],MODELS,spec['seeds']):
                    folder = output/'fits'/subject/f'fold_{fold}'/condition/name/f'seed_{seed}'
                    receipt = read_json(folder/'receipt.json')
                    assert sha256(folder/'weights.pt')==receipt['files']['weights.pt']
                    net = nets[name]
                    net.load_state_dict(torch.load(folder/'weights.pt',map_location='cpu',weights_only=True))
                    for speed in SPEEDS:
                        data = reference[speed]
                        signal = data['x'] if name=='mlp' else waveform(raw[speed]['x'])
                        signal = torch.as_tensor(signal,dtype=torch.float32,device='cuda')
                        pred = torch.cat([net(x).reshape(-1) for x in signal.split(256)]).cpu().numpy().astype(float)
                        assert pred.shape==data['y'].shape and np.isfinite(pred).all()
                        grouped[name,subject,condition,seed,speed].append(dict(
                            actual=data['y'],prediction=pred,time=data['time'],groups=int(fold)*100+data['cycle']))
                        predictions.extend(dict(model=name,subject=subject,fold=fold,condition=condition,seed=seed,
                            test_speed=speed,cycle=int(c),time_seconds=float(t),actual_rad_s=float(y),
                            predicted_rad_s=float(v)) for c,t,y,v in zip(data['cycle'],data['time'],data['y'],pred))
    rows = []
    partitions = defaultdict(list)
    for (name,subject,condition,seed,speed), parts in grouped.items():
        assert len(parts)==5
        data = concatenate(parts)
        score = metrics(data,np.ones(len(data['actual']),dtype=bool),relative=True)
        residual = data['prediction']-data['actual']
        centered = data['actual']-data['actual'].mean()
        sst = centered@centered
        score['r2'] = float(1-(residual@residual)/sst) if sst>0 else None
        row = dict(model=name,subject=subject,condition=condition,seed=seed,test_speed=speed,**score)
        rows.append(row)
        partitions[name,subject,condition,speed].append(row)
    metrics_used = ('rmse','nrmse','r2')
    by_subject = []
    for (name,subject,condition,speed),group in partitions.items():
        assert len(group)==len(spec['seeds'])
        by_subject.append(dict(model=name,subject=subject,condition=condition,test_speed=speed,
            **{k:float(np.mean([row[k] for row in group])) for k in metrics_used}))
    matrix = []
    for name,condition,speed in product(MODELS,manifest['config']['conditions'],SPEEDS):
        group = [row for row in by_subject if (row['model'],row['condition'],row['test_speed'])==(name,condition,speed)]
        assert len(group)==len(manifest['subjects'])
        matrix.append(dict(model=name,condition=condition,test_speed=speed,
            **{k:float(np.mean([row[k] for row in group])) for k in metrics_used}))
    for file,values in (('subject_seed_metrics',rows),('subject_metrics',by_subject),
                        ('performance_matrices',matrix),('oof_predictions',predictions)):
        write_csv(output/f'{file}.csv',values)


def run_study(config, run_id, workers, *, check=False):
    config, root = Path(config), ROOT
    spec = read_json(config)
    output = root/spec['output_root']/run_id
    output.mkdir(parents=True,exist_ok=True)
    spec['networks'] = {name:read_json(root/path)['network'] for name,path in spec['waveform_networks'].items()}
    archived = root/spec['frozen_reference']
    prepared = output/'folds'/'manifest.json'
    if not prepared.is_file():
        prepare(root/spec['preparation'],output=prepared.parent,waveform=True)
    confirm_fold_identity(prepared,archived)
    manifest = read_json(prepared)
    files = (config,Path(__file__),Path(__file__).with_name('elbow_cross_dataset.py'),
             Path(__file__).with_name('ultra_speed_decoding')/'raw_sat_study.py',
             Path(__file__).with_name('ultra_speed_decoding')/'raw_sat.py',
             Path(__file__).with_name('ultra_speed_decoding')/'raw_waveform_controls.py',
             Path(__file__).with_name('ultra_speed_decoding')/'trial_losses.py',
             Path(__file__).with_name('ultra_speed_decoding')/'control_models.py',
             Path(__file__).with_name('motion_decoding')/'models.py')
    identity = dict(config=spec,code={p.resolve().relative_to(root).as_posix():sha256(p) for p in files},
                    prepared_sha256=sha256(prepared),frozen_reference_sha256=sha256(archived),
                    torch=str(torch.__version__),device=torch.cuda.get_device_name())
    jobs = [(subject,fold,condition,name,seed) for subject,folds in manifest['subjects'].items()
            for fold in folds for condition,name,seed in product(manifest['config']['conditions'],MODELS,spec['seeds'])]
    plan = output/'plan.json'
    complete = output/'complete.json'
    if complete.exists():
        raise FileExistsError(complete)
    if plan.exists():
        assert read_json(plan)==identity
    else:
        write_json(plan,identity)
    if check:
        spec['training'] = {**spec['training'],'updates':55}
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(prefix='elbow_first_stage_smoke_') as tmp:
            for name in MODELS:
                job=(next(iter(manifest['subjects'])),'1','mixed',name,spec['seeds'][0])
                _,result=fit_one(prepared,Path(tmp),spec,job)
                print('Smoke',*job,result['selected_step'],flush=True)
        return
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(fit_one,prepared,output,spec,job) for job in jobs]
        for count,future in enumerate(as_completed(futures),1):
            job,result = future.result()
            print(f'{count}/{len(jobs)}',*job,result['steps'],f"{result['seconds']:.1f}s",flush=True)
    evaluate_matrix(output,prepared,spec)
    write_json(complete,dict(status='evaluated',training_mode='exploratory',fits=len(jobs),
                            evaluation_files={p.name:sha256(p) for p in output.glob('*.csv')}))
    return output
