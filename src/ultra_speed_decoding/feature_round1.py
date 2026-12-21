"""Train the frozen 200 ms TD feature groups and export validation predictions."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import multiprocessing as mp
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback

from . import window_round1 as window
from .data import ROOT, SPEEDS, configured_path, digest, read_json, write_json
from .feature_models import build_model, select_inputs
from .speed_features import prepare_subject, relations, spectrum, trends, wave_features
from .training import new_run, select_pools
from .window_common import TRAINING_SPLITS
from src.preprocessing.emg import sha256

td, np, torch = window.td, window.np, window.torch
DEFAULT = ROOT / 'configs/ultra_speed_decoding/td_feature_screening.json'
MODELS = ('F0','F1','F2','F3','F3C','F4','F5')


def context(spec):
    reference = configured_path(spec['window_run'])
    screen = read_json(reference/'window_screen_manifest.json')
    status = read_json(reference/'run_status.json')
    source = reference/'data'/'window_common_manifest.json'
    common = read_json(source)
    _, _, dataset, base = window.context(screen['config'])
    actual = {**base['training'], 'optimizer':'adam', 'dropout':base['network']['dropout']}
    expected = {'train':19265,'validation':5538}
    counts = {split:sum(entry['files'][f'{split}/{s}']['windows']
                        for entry in common['subjects'].values() for s in SPEEDS) for split in TRAINING_SPLITS}
    if (status['state'] != 'completed' or status['completed'] != 48 or sha256(source) != screen['common_manifest_sha256']
            or common['original_fingerprint'] != dataset['fingerprint'] or screen['base_td'] != base
            or spec['subjects'] != screen['config']['subjects'] or spec['seeds'] != screen['config']['seeds']
            or tuple(spec['model_order']) != MODELS or counts != expected
            or any(actual.get(k)!=v for k,v in spec['training'].items())):
        raise ValueError('Feature experiment and archived W200 protocol differ')
    return reference,screen,common,dataset,base


def build_cache(directory, reference, common, dataset, spec):
    directory.mkdir(parents=True,exist_ok=False)
    record, checks = {}, []
    for subject in spec['subjects']:
        parts, statistics, diagnostic = prepare_subject(reference/'data',common,dataset,subject)
        folder = directory/subject
        folder.mkdir()
        files = {}
        for (split,speed),values in parts.items():
            path=folder/f'{split}_{speed}.npz'
            np.savez_compressed(path,**values)
            files[f'{split}/{speed}'] = dict(name=path.name,sha256=sha256(path),count=len(values['y']),
                                            trial_id=values['trial_id'].item())
        record[subject] = dict(statistics=statistics,files=files)
        checks.extend(diagnostic)
        print(f'{subject}: exact W200 feature match; derived features materialized.',flush=True)
    td.csv_table(directory/'feature_quality.csv',checks)
    manifest=dict(version=spec['method_version'],splits=list(TRAINING_SPLITS),
                  source_w200_fingerprint=common['fingerprints_by_length']['W200'],subjects=record,
                  cache_key=['subject','trial_id','split','ik_tick','source_w200_fingerprint','version','model_id'],
                  constant_features='training SD below 1e-8 transforms to zero',
                  spectral_frequency_hz=[20,80,150,250,450])
    write_json(directory/'feature_manifest.json',manifest)
    return manifest


def load_subject(data_dir, cache, subject, name):
    info=cache['subjects'][subject]
    result,scaler={},None
    for split,s in product(TRAINING_SPLITS,SPEEDS):
        book=info['files'][f'{split}/{s}']
        path=data_dir/subject/book['name']
        if sha256(path)!=book['sha256']:
            raise ValueError(f'Feature cache changed: {path}')
        with np.load(path,allow_pickle=False) as archive:
            values={k:archive[k] for k in archive.files}
        result[split,s],scaler=select_inputs(values,info['statistics'],name)
    return ({s:result['train',s] for s in SPEEDS},{s:result['validation',s] for s in SPEEDS},scaler)


def reuse_f0(reference, screen, common, subject, seed, device, info, valid):
    if device!=screen['environment']['device']:
        return None, 'formal device differs from W200'
    path=reference/'fits'/'W200'/subject/f'seed_{seed}'
    try:
        result=td.load_result(reference,'W200',subject,seed)
        if result is None:
            raise FileNotFoundError(path)
        fit=result['fit']
        if (fit['data_fingerprint']!=common['fingerprints_by_length']['W200']
                or fit['completed_updates']!=screen['base_td']['training']['updates']
                or any(fit[k]!=info[k] for k in ('batch_sha256','initialization_sha256','parameter_count'))):
            raise ValueError('Archived fit fingerprint, budget or pairing differs')
        fresh=td.flattened(valid)
        frozen_bins=np.concatenate([valid[s]['speed_bin'] for s in SPEEDS])
        prediction=td.archive(path/'validation_predictions.npz',fresh,frozen_bins)
        with np.load(path/'validation_predictions.npz',allow_pickle=False) as saved:
            for key in ('cycle_in_split','frozen_index'):
                np.testing.assert_array_equal(saved[key],np.concatenate([valid[s][key] for s in SPEEDS]))
            np.testing.assert_array_equal(saved['ik_tick'],np.concatenate([valid[s]['tick'] for s in SPEEDS]))
        return (prediction,fit,path), 'W200 verified'
    except (OSError,ValueError,KeyError,AssertionError) as exc:
        return None, str(exc)


def train_job(run,spec,cache,reference,screen,common,base,name,subject,seed,device,*,short=False):
    folder=run/'fits'/name/subject/f'seed_{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(base['training']['threads'])
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    train,valid,scaler=load_subject(run/'data',cache,subject,name)
    model,info=build_model(base,spec,name,scaler,seed)
    size=spec['models'][name]['sequence_features']
    if any(d['x'].shape[1:]!=(size//2,2,20) for d in (*train.values(),*valid.values())):
        raise ValueError(f'Invalid feature tensor shape: {name}')
    pools=select_pools(train,base,seed)
    batches,batch_hash=td.schedule(pools,base['training'],seed)
    info['batch_sha256']=batch_hash
    complete=len(batches)
    if short:
        batches=batches[:2]
    reused,reason=(reuse_f0(reference,screen,common,subject,seed,device,info,valid)
                   if name=='F0' and not short else (None,None))
    record=dict(model=name,subject=subject,seed=seed,target_unit='rad/s',**info,reused_from=None,reuse_check=reason,
                completed_updates=len(batches),sequence_features=size,summary_features=spec['models'][name]['summary_features'])
    if reused:
        prediction,saved,path=reused
        record.update(reused_from=str(path),reused_model_sha256=sha256(path/'model.pt'),
                      selected_step=saved['selected_step'],validation_mse_rad_s_squared=saved['validation_mse_rad_s_squared'])
        (folder/'selection_history.csv').write_bytes((path/'selection_history.csv').read_bytes())
        model_filename=None
    else:
        if name=='F0' and not short:
            print(f'F0 {subject}/{seed} refit: {reason}',flush=True)
        model=model.to(device)
        best,history,duration=window.fit(model,base['network'],batches,base,train,valid,seed,device)
        window.synchronize(device)
        start=perf_counter()
        prediction=np.concatenate([window.infer(model,valid[s],device) for s in SPEEDS])
        window.synchronize(device)
        record.update(selected_step=best['selected_step'],validation_mse_rad_s_squared=best['validation_mse_rad_s_squared'],
                      train_seconds=duration,inference_export_seconds=perf_counter()-start)
        torch.save({**record,**best,'base':base,'spec':spec,'scaler':scaler,
                    'feature_source':cache['source_w200_fingerprint']},folder/'model.pt')
        td.csv_table(folder/'selection_history.csv',history)
        model_filename='model.pt'
    if prediction.shape!=(sum(len(valid[s]['y']) for s in SPEEDS),) or not np.isfinite(prediction).all():
        raise ValueError(f'Invalid exported predictions: {name}')
    packed={k:np.concatenate([valid[s][k] for s in SPEEDS]) for k in ('y','time','tick','speed_bin','cycle_in_split','frozen_index')}
    np.savez_compressed(folder/'validation_predictions.npz',actual_rad_s=packed.pop('y'),time_seconds=packed.pop('time'),
                        ik_tick=packed.pop('tick'),predicted_rad_s=prediction,**packed,
                        trial_speed=np.repeat(SPEEDS,[len(valid[s]['y']) for s in SPEEDS]),
                        trial_id=np.repeat([valid[s]['trial_id'].item() for s in SPEEDS],[len(valid[s]['y']) for s in SPEEDS]))
    assert short or record['completed_updates']==complete
    files=['selection_history.csv','validation_predictions.npz']+([model_filename] if model_filename else [])
    result=dict(fit=record,files={file:sha256(folder/file) for file in files})
    write_json(folder/'result.tmp',result)
    (folder/'result.tmp').replace(folder/'result.json')
    return result


def validate_pairing(results):
    if len({fit['base_trainable_sha256'] for fit in results.values()})!=1:
        raise ValueError('The original TD initialization differs across feature groups')
    if len({fit['batch_sha256'] for fit in results.values()})!=1:
        raise ValueError('The common target batches differ across feature groups')
    if results['F0']['parameter_count']!=115457 or results['F1']['parameter_count']!=115457:
        raise ValueError('F0 and F1 should both have the original TD parameter count')
    if (results['F3']['initialization_sha256']!=results['F3C']['initialization_sha256']
            or results['F3']['parameter_count']!=115841 or results['F3C']['parameter_count']!=115841):
        raise ValueError('F3/F3C must have the same initialization and late-fusion structure')


def synthetic_checks():
    time=np.arange(20)/2000
    low=np.sin(2*np.pi*100*time)
    high=np.sin(2*np.pi*400*time)
    examples=np.stack((np.zeros((20,2)),np.stack((low,low),axis=1),
                       np.stack((5*low,5*low),axis=1),np.stack((high,high),axis=1)))
    w=wave_features(examples,np.array([1.,1.]))
    assert np.isfinite(w).all() and np.all(w[0]==0)
    np.testing.assert_allclose(w[1,2],w[2,2],rtol=.02)
    assert np.all(w[3,0]>w[1,0]) and np.all(w[3,2]>w[1,2])
    t=np.arange(400)/2000
    signal=np.stack((np.sin(2*np.pi*100*t),np.sin(2*np.pi*200*t)),axis=1)[None]
    p,s=spectrum(signal)
    assert np.all(p>0)
    np.testing.assert_allclose(s[:,2:].sum(axis=1),1.)
    np.testing.assert_allclose(s[0,1],[100,200])
    activity=np.broadcast_to(np.array([2.,1.])[None,:,None],(1,2,20))
    a=relations(activity,np.ones(2))
    b=relations(activity[:,::-1],np.ones(2))
    np.testing.assert_allclose(a[:,:,0],b[:,:,0])
    np.testing.assert_allclose(a[:,:,1],-b[:,:,1])
    t=trends(activity,np.ones(2))
    np.testing.assert_allclose(t[:,:2],0.)


def check(spec,reference,screen,common,dataset,base,device):
    synthetic_checks()
    with TemporaryDirectory(prefix='td_feature_check_') as tmp:
        root=Path(tmp)
        cache=build_cache(root/'data',reference,common,dataset,spec)
        subject,seed=spec['subjects'][0],spec['seeds'][0]
        results={}
        for name in MODELS:
            result=train_job(root,spec,cache,reference,screen,common,base,name,subject,seed,device,short=True)
            results[name]=td.load_result(root,name,subject,seed)['fit']
            assert results[name]==result['fit'] and results[name]['completed_updates']==2
        validate_pairing(results)
        train,_,_=load_subject(root/'data',cache,subject,'F0')
        f1_train,_,_=load_subject(root/'data',cache,subject,'F1')
        for s in SPEEDS:
            np.testing.assert_array_equal(train[s]['x'][:,0],f1_train[s]['x'][:,0])
        reusable=0
        for subject in spec['subjects']:
            train,valid,scaler=load_subject(root/'data',cache,subject,'F0')
            for seed in spec['seeds']:
                torch.manual_seed(seed)
                _,info=build_model(base,spec,'F0',scaler,seed)
                _,sha=td.schedule(select_pools(train,base,seed),base['training'],seed)
                result,reason=reuse_f0(reference,screen,common,subject,seed,screen['environment']['device'],
                                      {**info,'batch_sha256':sha},valid)
                if result is None:
                    print(f'F0 {subject}/{seed} would be refitted: {reason}',flush=True)
                reusable+=int(result is not None)
        print(f'Seven groups passed two-update checks on {device}. Reusable archived F0 fits: '
              f'{reusable}/{len(spec["subjects"])*len(spec["seeds"])}.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT)
    parser.add_argument('--device',choices=('cuda','cpu'))
    parser.add_argument('--workers',type=int)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--check',action='store_true',help='Validate all features and train seven short temporary fits')
    args=parser.parse_args()
    spec=read_json(args.config)
    device=args.device or ('cpu' if args.check else spec['device'])
    workers=spec['workers'] if args.workers is None else args.workers
    if not 1<=workers<=84 or args.check and args.resume:
        parser.error('Use 1–84 workers and choose either --check or --resume')
    if device=='cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    reference,screen,common,dataset,base=context(spec)
    if args.check:
        check(spec,reference,screen,common,dataset,base,device)
        return
    synthetic_checks()
    names=('feature_round1.py','feature_models.py','speed_features.py','window_common.py','window_round1.py','moe_round1.py','moe.py')
    frozen=dict(config=spec,config_sha256=sha256(args.config),window_screen_sha256=sha256(reference/'window_screen_manifest.json'),
                window_common_sha256=sha256(reference/'data'/'window_common_manifest.json'),
                source_w200_fingerprint=common['fingerprints_by_length']['W200'],base=base,
                code={**td.code_hashes(),**{n:sha256(Path(__file__).with_name(n)) for n in names}},
                environment=dict(device=device,gpu=torch.cuda.get_device_name() if device=='cuda' else None,
                                 python=sys.version,torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__),
                source_speed_bins={s:dataset['speed_bins'][s] for s in spec['subjects']},
                added_weight_seed='(seed + 1) * 71237, base TD slices copied unchanged',
                scope='train_and_validation_only',selection='minimum_equal_trial_unweighted_validation_mse')
    if args.resume:
        run=args.resume.resolve()
        snapshot=read_json(run/'feature_screen_manifest.json')
        if {k:v for k,v in snapshot.items() if k!='feature_cache_sha256'}!=frozen:
            raise ValueError('Resume requires unchanged features, configuration, code and device')
        file=run/'data'/'feature_manifest.json'
        if sha256(file)!=snapshot['feature_cache_sha256']:
            raise ValueError('Feature cache manifest changed')
        cache=read_json(file)
    else:
        run=new_run(configured_path(spec['output_root']),spec['method_version'])
        print(f'Preparing common W200 features in {run}',flush=True)
        try:
            cache=build_cache(run/'data',reference,common,dataset,spec)
            write_json(run/'feature_screen_manifest.json',dict(**frozen,feature_cache_sha256=sha256(run/'data'/'feature_manifest.json')))
        except BaseException as exc:
            write_json(run/'run_status.json',dict(state='feature_preparation_failed',error=str(exc)))
            raise
    status_path=run/'run_status.json'
    previous=read_json(status_path) if status_path.exists() else {}
    if previous.get('state')=='completed':
        print(f'Already completed: {run}')
        return
    jobs=list(product(MODELS,spec['subjects'],spec['seeds']))
    results={key:value for key in jobs if (value:=td.load_result(run,*key)) is not None}
    pending=[key for key in jobs if key not in results]
    failures=[]
    status=dict(state='training',total=len(jobs),completed=len(results),workers=workers,
                failure_history=previous.get('failure_history',[]))
    write_json(status_path,status)
    print(f'{len(pending)} unresolved groups on {device}; {workers} workers. {run}',flush=True)
    try:
        if pending:
            with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
                for group in (MODELS[:5],MODELS[5:]):
                    futures={pool.submit(train_job,run,spec,cache,reference,screen,common,base,*job,device):job
                             for job in pending if job[0] in group}
                    for future in as_completed(futures):
                        job=futures[future]
                        try:
                            results[job]=future.result()
                        except Exception as exc:
                            failures.append(dict(model=job[0],subject=job[1],seed=job[2],error=str(exc),
                                                 traceback=''.join(traceback.format_exception(exc))))
                            print(f'Failed {job}: {exc}',file=sys.stderr,flush=True)
                        else:
                            print(f'{len(results)}/{len(jobs)} {job}',flush=True)
                        status.update(completed=len(results),failure_history=previous.get('failure_history',[])+failures)
                        write_json(status_path,status)
        td.csv_table(run/'fit_summary.csv',[results[j]['fit'] for j in jobs if j in results])
        if failures:
            raise RuntimeError(f'{len(failures)} fits failed. Resume this run to retry incomplete fits.')
        for s,i in product(spec['subjects'],spec['seeds']):
            validate_pairing({name:results[name,s,i]['fit'] for name in MODELS})
        status.update(state='completed',reused_f0=sum(bool(r['fit']['reused_from']) for r in results.values()))
        print(f'Training and validation prediction export complete: {run}',flush=True)
    except BaseException as exc:
        status.update(state='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        write_json(status_path,status)


if __name__=='__main__':
    main()
