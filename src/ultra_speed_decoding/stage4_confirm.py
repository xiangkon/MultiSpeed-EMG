"""Isolated fixed-candidate training. Test split access requires a separate frozen protocol."""
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt, savgol_filter
from .stage4 import (V, PEOPLE, SPEEDS, M, SRC, CFG, read_json, context, atomic_json, stamp,
                     sha256, save, launch, schedule, dataset, archived, completed, array_hash)
from .scale_data import segment, extract_amplitude_features
from .data import load_features, thresholds
from .evaluation import speed_bin
from .mapping_protocol import combine
from .moe_evaluation import angle_events


def source():
    path = Path(context(M['spec'])[1]['dataset_manifest'])
    data = read_json(path)
    assert sha256(Path(data['dataset_config_path']))==data['source_dataset_config_sha256']
    assert sorted(data['scope'])==V['subjects']
    return path,data


def grid(path,data,p,split,access=None):
    if split=='test':
        assert access and (access/'test_access.json').is_file() and (access/'frozen_protocol.json').is_file()
    else:
        assert split in ('train','validation')
    cfg = data['config']
    assert cfg['sample_rate_hz']==2000 and cfg['kinematic_rate_hz']==100
    sos = butter(cfg['bandpass_order'],cfg['bandpass_hz'],fs=2000,btype='bandpass',output='sos')
    parts,original,events = {},{},{}
    banks,states,rows = [],[],[]
    for t in SPEEDS:
        scope = data['scope'][p][t]
        a = scope['splits'][split]
        assert scope['effective_range']['review_status']=='confirmed'
        root = Path(data['data_root'])/p/'Elbow Flexion'
        file = scope['trial']+'.csv'
        start = round(a['start_time']*100)
        ik = segment(root/'Processed IK'/file,start,a['ik_segment_samples'],100)[:,0]
        angle = np.deg2rad(ik)
        emg = segment(root/'EMG'/file,start*20,a['emg_segment_samples'],2000)
        signal = sosfiltfilt(sos,emg*1e6,axis=0)
        frozen = load_features(path,data,p,t,split)
        ticks = np.rint(frozen['time']*100).astype(np.int64)
        ix = ticks-start
        end = ix*20
        np.testing.assert_allclose(ticks/100,frozen['time'],rtol=0,atol=1e-8)
        np.testing.assert_allclose(extract_amplitude_features(signal,end-400,400),frozen['x'],rtol=1e-9,atol=1e-8)
        omega = savgol_filter(angle,21,3,deriv=1,delta=.01)
        np.testing.assert_allclose(omega[ix],frozen['y'],rtol=0,atol=1e-9)
        residual = angle-savgol_filter(angle,21,3)
        original[t] = dict(y=frozen['y'],angle_residual=residual[ix],label_noise=np.gradient(residual,.01)[ix])
        common = end-1200>=round(cfg['filter_edge_ms']*2)
        end,ix,ticks = end[common],ix[common],ticks[common]
        starts = end[:,None]-np.arange(60,0,-1)*20
        physical,inverse = np.unique(starts,return_inverse=True)
        bank = extract_amplitude_features(signal,physical,20).reshape(-1,3,2)
        banks.append(bank)
        x = bank[inverse.reshape(starts.shape)[:,-20:]].transpose(0,2,3,1)
        times,y = frozen['time'][common],frozen['y'][common]
        cycle = np.searchsorted(a['cycle_boundaries_seconds'],times+1e-8,side='right')-1
        assert cycle.min()>=0 and cycle.max()<a['cycle_count'] and np.all(np.diff(ticks)>0)
        bins = speed_bin(y,data['speed_bins'][p])
        offset = start*20-round(scope['effective_range']['start_time_seconds']*2000)
        parts[t] = dict(x=x,y=y,tick=ticks,time=times,cycle_in_split=cycle,trial_id=np.array(scope['trial']),
                        speed_bin=bins,emg_end_index_in_effective_trial=offset+end)
        states.append(np.column_stack([y,angle[ix],savgol_filter(angle,21,3,deriv=2,delta=.01)[ix]]))
        if split=='test':
            events[t] = angle_events((start+np.arange(len(ik)))/100,ik,a,cfg)
        rows.append(dict(subject=p,split=split,trial=t,trial_id=scope['trial'],start=a['start_time'],
                         stop=a['stop_time_exclusive'],cycles=a['cycle_count'],windows=len(ix),
                         **{f'bin{i}':int((bins==i).sum()) for i in range(4)},keys=array_hash(ticks,cycle,y),td=array_hash(x)))
    state = np.vstack(states)
    meta = {}
    if split=='train':
        b = thresholds(original,cfg)
        for k in ['near_stationary_rad_s','low_upper_rad_s','medium_upper_rad_s']:
            np.testing.assert_allclose(b[k],data['speed_bins'][p][k],rtol=1e-8,atol=1e-9)
        unique = np.concatenate(banks)
        var = unique.var(0)
        scaler = dict(mean=unique.mean(0).ravel().tolist(),scale=np.where(var>1e-20,np.sqrt(var),1.).ravel().tolist(),
                      physical_subwindows=len(unique),training_scope='union_of_10ms_subwindows_used_by_common_W600_training_windows')
        scale = np.diff(np.percentile(state,[25,75],axis=0),axis=0)[0]/1.349
        meta = dict(scaler=scaler,bounds=data['speed_bins'][p],local=dict(scale=np.where(scale>0,scale,state.std(0)).tolist(),
                    phase_floor=float(np.percentile(abs(state[:,2]),10))))
    return parts,meta,state,events,rows


def prepare_v(run):
    root = run/'V'
    root.mkdir(exist_ok=True)
    path,data = source()
    records = []
    for p in V['subjects']:
        dest = root/p
        dest.mkdir(exist_ok=True)
        (run/'plans'/p).mkdir(exist_ok=True)
        for split in ('train','validation'):
            parts,meta,_,_,rows = grid(path,data,p,split)
            records.extend(rows)
            merged = combine(parts)
            if p in PEOPLE:
                with np.load(SRC/p/(split+'.npz')) as old:
                    for k,v in merged.items():
                        np.testing.assert_allclose(v,old[k],rtol=1e-8,atol=1e-7) if k=='x' else np.testing.assert_array_equal(v,old[k])
            else:
                np.savez(dest/(split+'.npz'),**merged)
            if split=='train':
                if p in PEOPLE:
                    ref = read_json(SRC/p/'meta.json')['scaler']
                    for k in ('mean','scale'):
                        np.testing.assert_allclose(meta['scaler'][k],ref[k],rtol=1e-8,atol=1e-8)
                atomic_json(dest/'meta.json',meta)
                for s in V['seeds']:
                    e,_ = schedule(parts,s)
                    target = run/'plans'/p/f'{s}.npy'
                    if target.exists():
                        np.testing.assert_array_equal(np.load(target),e)
                    else:
                        np.save(target,e)
        print('confirmed train and validation',p,flush=True)
    save(root/'split_audit.csv',records)
    atomic_json(root/'training_protocol.json',dict(test=V,dataset=sha256(path),time=stamp(),code=sha256(Path(__file__)),
                files={str(f.relative_to(run)):sha256(f) for f in [*root.glob('*/*.*'),*run.glob('plans/*/*.npy')]}))


def checkpoint(run,n,p,s):
    if p in PEOPLE and s<2:
        return archived(n,p,s)/('model.pt' if n=='V0' else 'equal.pt')
    return run/'V'/n/p/f'seed_{s}'/'equal.pt'


def train_confirm(run):
    manifest = read_json(run/'manifest.json')
    assert manifest['config']==CFG
    for f,h in manifest['code'].items():
        assert sha256(Path(__file__).with_name(f))==h
    root = run/'V'
    assert not (root/'test_access.json').exists()
    if not (root/'training_protocol.json').exists():
        prepare_v(run)
    protocol = read_json(root/'training_protocol.json')
    assert protocol['test']==V
    for f,h in protocol['files'].items():
        assert sha256(run/f)==h
    jobs = [(n,p,s) for s in V['seeds'] for p in V['subjects'] if p not in PEOPLE or s>=2 for n in V['models']]
    assert len(jobs)==86
    launch(run,root,jobs,5000)
    for n,p,s in jobs:
        assert completed(checkpoint(run,n,p,s).parent)['steps']==5000
