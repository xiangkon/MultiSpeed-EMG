"""Reference errors estimated strictly inside the original training cycles."""
from pathlib import Path
import h5py
import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt
from src.bham_speed_decoding import study as b, data as bd
from src.ultra_speed_decoding import data as u
from src.k2muse_speed_decoding.training import fit, predict

ROOT = b.ROOT
CONFIG = ROOT/'configs/gtca_shared_losses.json'
SPEC = u.read_json(CONFIG)


def context(name):
    ref = ROOT/SPEC[name]
    old = u.read_json(ref/'manifest.json')
    cfg = u.read_json(b.CONFIG)
    if name=='bham':
        if b.split_manifest(cfg)!=old:
            raise ValueError('Changed BHaM dataset or split')
        return ref,old,cfg,b.SPEEDS
    path = Path(old['dataset_manifest'])
    ds = u.read_json(path)
    if (u.sha256(path)!=old['identity']['dataset_sha256'] or
            u.sha256(Path(ds['dataset_config_path']))!=ds['source_dataset_config_sha256'] or
            ds['subjects']!=[f'P{i:02d}' for i in range(2,14)] or old['subjects']!=ds['subjects']):
        raise ValueError('Changed ULTra data')
    mixed = old['training_configs']['mixed']
    opt = mixed['training']
    cfg = dict(subjects=ds['subjects'],channels=['IM EMG4','IM EMG5'],seeds=opt['seeds'],
               updates=opt['updates'],validation_interval=opt['validation_interval'],
               batch_size=opt['batch_size'],waveform_lr=opt['learning_rate'],
               waveform_gradient_clip=opt['gradient_clip'],target_scale_rad_s=mixed['network']['target_scale_rad_s'],
               gtca_mixed_weights=[1/3]*3)
    return ref,old,cfg,u.SPEEDS


def bham_blocks(s,v,cfg):
    cycles = [c for c in bd.split_cycles(s) if c['speed']==v and c['split']=='train']
    mid = len(cycles)//2
    with h5py.File(bd.source(s),'r') as f:
        task = f[f'{s}/Biodex_RoM_Elbow']
        e,j = task['Emg/Raw'],task['JointAngles/Raw']
        ch = [list(e.attrs['Columns']).index(k) for k in cfg['channels']]
        t = e[:,0]
        for group in [cycles[:mid],cycles[mid:]]:
            parts = []
            for c in group:
                i,k = np.searchsorted(t,[c['start'],c['end']])
                parts.append(bd.windows(t[i:k],e[i:k][:,ch],j[i:k,list(j.attrs['Columns']).index('Velocity')],[c],cfg))
            yield {key: np.concatenate([r[key] for r in parts])
                   for key in ('x', 'features', 'y')}, [c['cycle'] for c in group]


def ultra_blocks(s,v,ds):
    scope = ds['scope'][s][v]
    bounds = scope['splits']['train']['cycle_boundaries_seconds']
    root = Path(ds['data_root'])
    trial = u.load_trial(root,s,scope['trial'])
    for path in trial['paths'].values():
        if u.sha256(path)!=ds['source_hashes'][path.relative_to(root).as_posix()]:
            raise ValueError(path)
    _,_,raw = u.read_emg(trial['paths']['raw_emg'],dict(sample_rate_hz=2000,samples_per_frame=20))
    cfg,t = ds['config'],trial['emg_time']
    sos = butter(cfg['bandpass_order'],cfg['bandpass_hz'],fs=2000,btype='bandpass',output='sos')
    for start,end in zip([bounds[0],bounds[len(bounds)//2]],[bounds[len(bounds)//2],bounds[-1]]):
        block,_ = u.extract_segment(trial['time'],trial['angle'],t,raw[:,:2],
                                    dict(start_time=start,stop_time_exclusive=end),cfg)
        mask = (t>=start-1e-8)&(t<end-1e-8)
        signal = sosfiltfilt(sos,raw[mask,:2]*1e6,axis=0)
        starts = np.searchsorted(t[mask],block['time']-1e-8)-400
        x = np.lib.stride_tricks.sliding_window_view(signal,400,axis=0)[starts]
        yield dict(x=x.astype('f'),features=block['x'],y=block['y']),[start,end]


def factory(name,channels):
    return b.GTCANet(target_scale=1.)


def calibrate(name,run,*,direct=False):
    torch.set_num_threads(1)
    ref,old,cfg,speeds = context(name)
    if direct:
        cfg = dict(cfg,target_scale_rad_s=1.0)
    ds = u.read_json(Path(old['dataset_manifest'])) if name=='ultra' else None
    meta = dict(spec=SPEC,config=cfg,reference_sha256=u.sha256(ref/'manifest.json'),
                source_sha256=u.sha256(Path(__file__)),torch=str(torch.__version__),gpu=torch.cuda.get_device_name())
    if direct:
        meta.update(method='direct_rad_s_crossfit_v1',unit='rad/s',
                    trainer_sha256=u.sha256(ROOT/'src/k2muse_speed_decoding/training.py'))
    run.mkdir(parents=True,exist_ok=True)
    manifest = run/'calibration.json'
    if manifest.exists():
        if u.read_json(manifest)!=meta:
            raise ValueError('Changed calibration')
    else:
        u.write_json(manifest,meta)
    for i,s in enumerate(cfg['subjects'],1):
        out = run/f'{s}.json'
        if out.exists():
            continue
        info = {}
        for v in speeds:
            blocks = list(ultra_blocks(s,v,ds) if ds else bham_blocks(s,v,cfg))
            folds = []
            for j in range(2):
                train,split = blocks[j]
                val,held = blocks[1-j]
                saved = fit({v:train},{v:val},'gtca',v,SPEC['reference_seed'],
                            dict(cfg,validation_interval=cfg['updates']),factory=factory)
                pred = predict(saved,{v:val},speed_order=[v],factory=factory)[v]
                mse = float(np.mean((pred-val['y'])**2))
                np.testing.assert_allclose(mse,saved['validation_mse'],rtol=1e-5)
                folds.append(dict(train=split,held=held,n=len(pred),mse=mse,schedule=saved['schedule_sha256']))
            rms = float(np.sqrt(sum(f['mse']*f['n'] for f in folds)/sum(f['n'] for f in folds)))
            if not np.isfinite(rms) or rms<=0:
                raise ValueError((s,v))
            info[v] = dict(rmse=rms,folds=folds)
        u.write_json(out,info)
        print(name,s,i,len(cfg['subjects']),[round(info[v]['rmse'],4) for v in speeds],flush=True)
