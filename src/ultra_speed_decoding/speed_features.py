"""Window-local waveform, spectrum, relation and trend features for TD."""
from itertools import product

import numpy as np
from scipy.signal import butter, sosfiltfilt

from src.motion_decoding.features import extract_amplitude_features
from src.preprocessing.emg import sha256
from .data import SPEEDS
from .window_common import TRAINING_SPLITS, array_hash, read_trial


def wave_features(subwindows, rms_scale):
    """Return [physical subwindow, ZC/SSC/NDRMS, muscle]."""
    x = np.asarray(subwindows, dtype=np.float64)
    rms = np.sqrt(np.mean(x*x, axis=1))
    d = np.diff(x, axis=1)
    delta, epsilon = .02*rms_scale, .01*rms_scale
    zc = np.mean((x[:,:-1]*x[:,1:] < 0)&(np.abs(d) >= delta), axis=1)
    ssc = np.mean((d[:,:-1]*d[:,1:] < 0)&(np.abs(d[:,:-1]) >= delta)&(np.abs(d[:,1:]) >= delta), axis=1)
    ndrms = np.sqrt(np.mean(d*d, axis=1))/(rms+epsilon)
    return np.stack((zc, ssc, ndrms), axis=1)


def spectrum(windows):
    """Return band power and unscaled 200 ms spectral summaries per muscle."""
    f = np.fft.rfftfreq(400, 1/2000)
    select = (f >= 20)&(f <= 450)
    f = f[select]
    x = (windows-windows.mean(axis=1, keepdims=True))*np.hanning(400)[None,:,None]
    power = np.abs(np.fft.rfft(x, axis=1)[:,select])**2
    total = power.sum(axis=1)
    q = np.divide(power, total[:,None,:], out=np.zeros_like(power), where=total[:,None,:] > 0)
    mnf = (f[None,:,None]*q).sum(axis=1)
    mdf = f[np.minimum((q.cumsum(axis=1) < .5).sum(axis=1), len(f)-1)]
    bounds = ((20,80),(80,150),(150,250),(250,451))
    energies = [q[:,(f >= low)&(f < high)].sum(axis=1) for low, high in bounds]
    summary = np.stack((mnf, mdf, *energies), axis=1)
    summary = np.where(total[:,None,:] > 0, summary, 0.)
    return total, summary


def relations(rms, q95):
    activity = rms/q95[None,:,None]
    total = activity.sum(axis=1)
    difference = (activity[:,0]-activity[:,1])/(total+.01)
    return np.stack((total,difference), axis=1)[:,None]


def trends(rms, median):
    log = np.log(rms/median[None,:,None]+.01)
    diff = np.diff(log, axis=-1, prepend=log[...,:1])
    slope = np.zeros_like(log)
    ratio = np.empty_like(log)
    squared = rms**2
    for j in range(log.shape[-1]):
        start = max(0,j-4)
        x = np.arange(start,j+1)
        centered = x-x.mean()
        if len(x)>1:
            local = log[...,start:j+1]-log[...,start:start+1]
            slope[...,j] = (local*centered).sum(axis=-1)/(centered**2).sum()
        short = np.sqrt(squared[...,start:j+1].mean(axis=-1))
        long = np.sqrt(squared[...,:j+1].mean(axis=-1))
        ratio[...,j] = short/(long+.01*median)
    return np.stack((diff,slope,ratio),axis=1)


def scale(values, axes):
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite training feature')
    mean, std = values.mean(axis=axes), values.std(axis=axes, ddof=0)
    constant = std < 1e-8
    return dict(mean=mean.ravel().tolist(), scale=np.where(constant, 1., std).ravel().tolist(),
                training_std=std.ravel().tolist(), constant=constant.ravel().tolist())


def raw_windows(prepared, subject, split, speed, record, data, trial):
    file = prepared/subject/record['file']
    if sha256(file) != record['sha256']:
        raise ValueError(f'Changed common window archive: {file}')
    with np.load(file, allow_pickle=False) as archive:
        arrays = {k:archive[k] for k in archive.files}
    arrays['x'] = np.ascontiguousarray(arrays['x'][...,-20:])
    if array_hash(arrays['x'], arrays['y'], arrays['tick']) != record['feature_hashes']['W200']:
        raise ValueError(f'Changed W200 features: {file}')
    time, emg, scope = trial
    segment = scope['splits'][split]
    cfg = data['config']
    inside = (time >= segment['start_time']-1e-8)&(time < segment['stop_time_exclusive']-1e-8)
    first = np.flatnonzero(inside)[0]
    ends = arrays['emg_end_index_in_effective_trial']-first
    segment_time = time[inside]
    if (len(segment_time) != segment['emg_segment_samples'] or np.any(ends>=len(segment_time))
            or np.any(ends-400 < round(cfg['filter_edge_ms']*2))
            or not np.allclose(segment_time[ends],arrays['time'],rtol=0,atol=1e-8)):
        raise ValueError(f'W200 target alignment differs: {subject}/{split}/{speed}')
    sos = butter(cfg['bandpass_order'],cfg['bandpass_hz'],fs=2000,btype='bandpass',output='sos')
    signal = sosfiltfilt(sos,emg[inside]*1e6,axis=0)
    starts = ends[:,None]-np.arange(20,0,-1)[None,:]*20
    unique, inverse = np.unique(starts, return_inverse=True)
    remap = inverse.reshape(starts.shape)
    physical = extract_amplitude_features(signal,unique,20).reshape(-1,3,2)
    regenerated = physical[remap].transpose(0,2,3,1)
    np.testing.assert_allclose(regenerated,arrays['x'],rtol=1e-9,atol=1e-8)
    raw_subwindows = signal[unique[:,None]+np.arange(20)]
    raw_200ms = signal[ends[:,None]-400+np.arange(400)]
    power, frequencies = spectrum(raw_200ms)
    return arrays, physical[:,0], raw_subwindows, remap, power, frequencies


def prepare_subject(prepared, window_manifest, data, subject):
    subject_info = window_manifest['subjects'][subject]
    trials = {s:read_trial(data,subject,s) for s in SPEEDS}
    raw = {(split,s):raw_windows(prepared,subject,split,s,subject_info['files'][f'{split}/{s}'],data,trials[s])
           for split,s in product(TRAINING_SPLITS,SPEEDS)}
    physical = np.concatenate([raw['train',s][1] for s in SPEEDS])
    median, q95 = np.quantile(physical,[.5,.95],axis=0)
    floor = 1e-6*np.median(np.concatenate([raw['train',s][4] for s in SPEEDS]),axis=0)
    if not np.isfinite([median,q95,floor]).all() or np.min([median,q95,floor]) <= 0:
        raise ValueError(f'Invalid training channel scale/power: {subject}')
    freq = np.concatenate([raw['train',s][5] for s in SPEEDS])
    ok = np.concatenate([raw['train',s][4] for s in SPEEDS])>floor
    if not ok.any(axis=0).all():
        raise ValueError(f'No valid training spectrum: {subject}')
    fallback = np.stack([freq[ok[:,i],:,i].mean(axis=0) for i in range(2)],axis=1)
    features, statistics, checks = {}, {}, []
    physical_wave, physical_relations = [], []
    for (split,s),(arrays,physical_rms,x,remap,power,summary) in raw.items():
        td = arrays['x']
        wave = wave_features(x,median)
        rel = relations(physical_rms[:,:,None],q95)[...,0]
        invalid = power <= floor
        summary = np.where(invalid[:,None,:],fallback[None],summary).reshape(-1,12)
        shape_td = np.concatenate((td.mean(axis=-1).reshape(-1,6),td.std(axis=-1).reshape(-1,6)),axis=1)
        all_features = dict(**arrays, wave=wave[remap].transpose(0,2,3,1),
                            relations=rel[remap].transpose(0,2,3,1),
                            trends=trends(td[:,0],median), spectrum=summary, td_summary=shape_td,
                            spectral_invalid=invalid)
        if not all(np.isfinite(all_features[k]).all() for k in ('wave','relations','trends','spectrum','td_summary')):
            raise ValueError(f'Nonfinite feature: {subject}/{split}/{s}')
        features[split,s] = all_features
        if split=='train':
            physical_wave.append(wave)
            physical_relations.append(rel)
        for channel in range(2):
            low = td[:,0,channel] < median[channel]
            values = all_features['wave'][:,:,channel].transpose(0,2,1)[low]
            checks.append(dict(subject=subject,split=split,trial=s,channel=channel,windows=len(td),
                               physical_subwindows=len(x),spectral_invalid=int(invalid[:,channel].sum()),
                               low_amplitude_observations=len(values),
                               **{f'{name}_{suffix}':value for j,name in enumerate(('zc','ssc','ndrms'))
                                  for suffix,value in (
                                      ('zero_fraction',float(np.mean(values[:,j]==0)) if len(values) else None),
                                      ('p50',float(np.median(values[:,j])) if len(values) else None),
                                      ('p99',float(np.quantile(values[:,j],.99)) if len(values) else None))}))
    v=lambda k:np.concatenate([features['train',s][k] for s in SPEEDS])
    statistics.update(td=subject_info['scaler'], wave=scale(np.concatenate(physical_wave),0),
                      relation=scale(np.concatenate(physical_relations),0), trend=scale(v('trends'),(0,3)),
                      spectrum=scale(v('spectrum'),0), td_summary=scale(v('td_summary'),0),
                      waveform_median=median.tolist(), waveform_q95=q95.tolist(),
                      spectral_power_floor=floor.tolist(), spectral_fallback=fallback.tolist(),
                      wave_relation_scope='unique_physical_10ms_subwindows_in_common_training_W200',
                      trend_scope='common_training_targets_equal_weight_including_actual_sequence_positions',
                      summary_scope='unique_common_training_target_windows')
    return features, statistics, checks
