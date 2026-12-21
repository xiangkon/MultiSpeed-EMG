"""Development-only data and archive audit for feature and history experiments."""
import csv
from itertools import product
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt, savgol_filter

from src.motion_decoding.models import fit_scaler
from . import stage4 as prior
from .mapping_stage2 import plan_file
from .scale_data import segment
from .window_common import array_hash, extract_amplitude_features

ROOT = prior.ROOT
CONFIG = ROOT/'configs/ultra_speed_decoding/stage5.json'
CFG = prior.read_json(CONFIG)
ARCHIVE = prior.DEST/CFG['stage4_development']
OUTPUT = prior.OUT.parent/'feature_timescale_stage5'
SPLITS = ('train', 'validation')
SPEEDS = prior.SPEEDS


def check_selection(path, archive, speeds):
    with path.open(encoding='utf-8-sig') as stream:
        history = list(csv.DictReader(stream))
    assert [int(row['step']) for row in history] == list(range(50, 5001, 50))
    for rule, step in archive.items():
        if rule == 'endpoint':
            assert step == 5000
            continue
        cols = ('slow',) if rule == 'slow' else speeds
        by_mse = lambda row: np.mean([float(row[c] if c in row else row[f'validation_{c}_mse']) for c in cols])
        assert step == int(min(history, key=by_mse)['step'])


def check_predictions(folder, valid, legacy=False, rule='equal', original=False):
    with np.load(folder/('validation_predictions.npz' if legacy else f'{rule}.npz')) as saved:
        fields = {'ik_tick':'tick', 'trial_speed':'trial', 'cycle_in_split':'cycle_in_split',
                  'trial_id':'trial_id', 'actual_rad_s':'y', 'speed_bin':'speed_bin'} if legacy else {
                      'tick':'tick', 'cycle':'cycle_in_split', 'trial':'trial'}
        for left, right in fields.items():
            if original and left=='cycle' and left not in saved:
                continue
            np.testing.assert_array_equal(saved[left], valid[right])
        prediction = saved['predicted_rad_s' if legacy else 'prediction']
        assert prediction.shape == valid['y'].shape and np.isfinite(prediction).all()
    return prediction


def fit_features(train, valid):
    raw = train['raw']
    flat = raw.reshape(-1, 20, 2)
    _, unique = np.unique(train['raw_start'].ravel(), return_index=True)
    _, quiet = np.unique(train['raw_start'][train['speed_bin']==0].ravel(), return_index=True)
    quiet = np.flatnonzero(np.repeat(train['speed_bin']==0, 20))[quiet]
    diff = abs(np.diff(flat, axis=1))
    fallback = len(quiet) < 100
    threshold = np.percentile(diff[unique if fallback else quiet], 25 if fallback else 95, axis=(0, 1))
    rms_sum = np.sqrt((flat[unique]**2).mean(1)).sum(1)
    scale = np.median(rms_sum[rms_sum>0])
    eps = 1e-6*scale
    for d in (train, valid):
        windows = d['raw']
        delta = np.diff(windows, axis=2)
        big = abs(delta)>threshold
        zc = (windows[:, :, 1:]*windows[:, :, :-1]<0) & big
        ssc = (delta[:, :, 1:]*delta[:, :, :-1]<0) & big[:, :, 1:] & big[:, :, :-1]
        amplitude = d['x'][:, 0, :, -20:].transpose(0, 2, 1)
        total = amplitude.sum(-1)
        relations = np.stack(((amplitude[..., 0]-amplitude[..., 1])/(total+eps), np.log1p(total/scale)), -1)
        change = np.diff(np.log(amplitude+eps), axis=1, prepend=np.log(amplitude[:, :1]+eps))
        d['tdplus'] = np.concatenate((d['x'][..., -20:],
            np.stack((zc.mean(2), ssc.mean(2), big.mean(2), change, relations), axis=1).transpose(0,1,3,2)), axis=1)
    td = train['tdplus'].transpose(0,3,1,2).reshape(-1,16)
    mu, sd, constant = fit_scaler(td)
    for d in (train, valid):
        d['tdplus'] = np.where(constant.reshape(1,8,2,1), mu.reshape(1,8,2,1), d['tdplus'])
    raw_mu, raw_sd, _ = fit_scaler(flat[unique].reshape(-1, 2))
    return dict(threshold=threshold.tolist(), fallback=bool(fallback), quiet_subwindows=len(quiet),
                raw_subwindows=len(unique), rms_scale=float(scale), tdplus_keys=array_hash(train['tick'],train['raw_start']),
                raw_keys=array_hash(train['raw_start'].ravel()[unique]), mean=mu.tolist(), scale=sd.tolist(),
                constant=np.flatnonzero(constant).tolist(), raw_mean=raw_mu.tolist(), raw_scale=raw_sd.tolist())


def prepare(run, cache, *, refresh=False):
    ctx = prior.context(prior.M['spec'])
    _, screen, common = ctx
    data = prior.read_json(screen['dataset_manifest'])
    ds = data['config']
    assert set(('P01','P05')) <= set(data['excluded_subjects'])
    assert CFG['subjects']==prior.PEOPLE and CFG['q_rad_s']==prior.Q
    assert [ds[k] for k in ('sample_rate_hz','kinematic_rate_hz','stride_ms','bandpass_order',
                            'label_smoothing_frames','label_polynomial_order')]==[2000,100,20,4,21,3]
    budget = prior.BASE['training']
    assert [budget[k] for k in ('updates','batch_size','learning_rate','validation_interval','gradient_clip')]==[5000,64,CFG['learning_rate'],50,1]
    assert prior.BASE['network']['dropout']==CFG['dropout']
    sos = butter(4, ds['bandpass_hz'], fs=2000, btype='bandpass', output='sos')
    rows, key_rows, verified, features = [], [], [], []
    if not refresh:
        (run/'plans').mkdir()
    for person in CFG['subjects']:
        path = cache/person
        path.mkdir()
        if not refresh:
            (run/'plans'/person).mkdir()
        tr, va, sc = prior.load(ctx, person)
        rows.extend(prior.audit_subject(ctx,person,tr,va,sc))
        lengths = prior.window.load_subject(ctx[0]/'data',common,screen['config'],person,'W600')
        meta = prior.read_json(prior.SRC/person/'meta.json')
        assert sc==meta['scaler']==common['subjects'][person]['scaler']
        data_by_split = {}
        for split, parts, long in zip(SPLITS,(tr,va),lengths):
            d = prior.combine(parts)
            with np.load(prior.SRC/person/f'{split}.npz') as saved, np.load(
                prior.OLD/'sampling'/person/f'{split}_keys.npz') as keys:
                for k,v in d.items():
                    np.testing.assert_array_equal(saved[k],v)
                    if k!='x':
                        np.testing.assert_array_equal(keys[k],v)
                d['theta'] = saved['theta']
            np.testing.assert_array_equal(prior.combine(long)['x'][..., -20:], d['x'])
            d['x'] = prior.combine(long)['x']
            raw, starts, phase, accel = [], [], [], []
            offset = 0
            for speed in SPEEDS:
                spec = data['scope'][person][speed]
                part = spec['splits'][split]
                first = round(part['start_time']*100)
                ticks = parts[speed]['tick']
                ends = (ticks-first)*20
                folder = Path(data['data_root'])/person/'Elbow Flexion'
                filename = spec['trial']+'.csv'
                assert ends.min()>=1200 and ticks[-1]/100 < part['stop_time_exclusive']
                if 'test' in spec['splits']:
                    assert part['stop_time_exclusive']<=spec['splits']['test']['start_time']+1e-8
                signal = sosfiltfilt(sos,segment(folder/'EMG'/filename,first*20,part['emg_segment_samples'],2000)*1e6,axis=0)
                raw.append(signal[ends[:,None]-np.arange(400,0,-1)].reshape(-1,20,20,2))
                local = ends[:,None]-20*np.arange(20,0,-1)
                starts.append(local+offset)
                offset += len(signal)
                td = extract_amplitude_features(signal,local.ravel(),20)
                np.testing.assert_allclose(td.reshape(-1,20,3,2).transpose(0,2,3,1),parts[speed]['x'],atol=1e-7,rtol=1e-8)
                theta = np.deg2rad(segment(folder/'Processed IK'/filename,first,part['ik_segment_samples'],100)[:,0])
                idx = ticks-first
                np.testing.assert_allclose(savgol_filter(theta,21,3,deriv=1,delta=.01)[idx],parts[speed]['y'],rtol=0,atol=1e-9)
                accel.append(savgol_filter(theta,21,3,deriv=2,delta=.01)[idx])
                bounds = np.array(part['cycle_boundaries_seconds'])
                cycle = parts[speed]['cycle_in_split']
                assert (cycle>=0).all() and (cycle<len(bounds)-1).all()
                progress = (ticks/100-bounds[cycle])/(bounds[cycle+1]-bounds[cycle])
                assert ((progress>=-1e-7)&(progress<1+1e-7)).all()
                phase.append(progress%1)
                key_rows.extend(dict(subject_id=person, trial_id=spec['trial'], split=split,
                    cycle_id=int(c), target_sample_idx=int(t), speed_group=int(b)) for c,t,b in
                    zip(cycle,ticks,parts[speed]['speed_bin']))
            d.update(raw=np.concatenate(raw),raw_start=np.concatenate(starts),phase=np.concatenate(phase),
                     acceleration=np.concatenate(accel))
            data_by_split[split] = d
        train, valid = (data_by_split[s] for s in SPLITS)
        for seed in CFG['seeds']:
            plan, checksum = prior.schedule(tr,seed)
            np.testing.assert_array_equal(plan,np.load(plan_file(prior.OLD,person,seed))['E'])
            np.testing.assert_array_equal(plan,np.load(ARCHIVE/'plans'/person/f'{seed}.npy'))
            assert int((plan<len(tr['slow']['y'])).sum())==106666
            frozen_plan = run/'plans'/person/f'{seed}.npy'
            if refresh:
                np.testing.assert_array_equal(np.load(frozen_plan),plan)
            else:
                np.save(frozen_plan,plan)
            for model in ('W200','M2','M2+L4','K1','K2'):
                max_reference_diff = ''
                folder = ARCHIVE/model/person/f'seed_{seed}'
                record = prior.completed(folder)
                assert record['steps']==5000 and record['schedule']==array_hash(plan)
                check_selection(folder/'validation.csv',record['selection'],SPEEDS)
                for rule in record['selection']:
                    check_predictions(folder,valid,rule=rule)
                if model=='K2':
                    with np.load(folder/'training.npz') as trace:
                        assert trace['exposure'].sum()==trace['sizes'].sum()==106666
                        np.testing.assert_array_equal(trace['exposure'],np.bincount(plan[plan<len(tr['slow']['y'])],minlength=len(train['y'])))
                else:
                    reference = prior.archived(model,person,seed)
                    if model!='K1':
                        assert prior.completed(reference)
                        ref = check_predictions(reference,valid,legacy=model=='W200',original=True)
                        max_reference_diff = float(abs(check_predictions(folder,valid)-ref).max())
                        if model=='W200':
                            orig = prior.torch.load(reference/'model.pt',map_location='cpu',weights_only=True)['state_dict']
                            replay = prior.torch.load(folder/'equal.pt',map_location='cpu',weights_only=True)['state_dict']
                            assert orig.keys()==replay.keys() and all(prior.torch.equal(orig[k],replay[k]) for k in orig)
                        else:
                            assert max_reference_diff<=1e-5
                verified.append(dict(subject=person,seed=seed,model=model,archive=str(folder),
                    result_sha256=prior.sha256(folder/'result.json'),selection=record['selection']['equal'] if 'equal' in record['selection'] else record['selection']['slow'],
                    max_reference_diff=max_reference_diff))
            for name, ms in zip(('W100','W200','W400','W600'),CFG['window_ms']):
                folder = ctx[0]/'fits'/name/person/f'seed_{seed}'
                record = prior.completed(folder)['fit']
                assert record['batch_sha256']==checksum and record['completed_updates']==5000 and record['window_ms']==ms
                assert record['parameter_count']==115457 and record['data_fingerprint']==common['fingerprints_by_length'][name]
                assert record['initialization_sha256']==prior.completed(prior.archived('W200',person,seed))['fit']['initialization_sha256']
                check_selection(folder/'selection_history.csv',{'equal':record['selected_step']},SPEEDS)
                check_predictions(folder,valid,True)
                verified.append(dict(subject=person,seed=seed,model=f'C{ms}',archive=str(folder),
                    result_sha256=prior.sha256(folder/'result.json'),selection=record['selected_step'],max_reference_diff=''))
        spec = fit_features(train,valid)
        features.append(dict(subject=person,**spec))
        prior.atomic_json(path/'meta.json',dict(**meta,stage5=spec))
        for split, d in data_by_split.items():
            np.savez(path/f'{split}.npz',**d)
        print('data and archives verified',person,flush=True)
    val = [r for r in rows if r['split']=='validation']
    assert [sum(r[k] for r in val) for k in ('windows','bin0','bin1','bin2','bin3','within','pairs')]==[5538,551,1566,1633,1788,1285,1302]
    assert sum(r['windows'] for r in rows if r['split']=='train')==19265
    assert sum(r['bin1'] for r in val if r['trial']=='slow')==597
    assert len({tuple(r[k] for k in list(r)[:5]) for r in key_rows})==len(key_rows)==24803
    if refresh:
        return
    prior.save(run/'data_keys.csv',key_rows)
    prior.save(run/'split_audit.csv',rows)
    prior.save(run/'reuse.csv',verified)
    (run/'B').mkdir()
    prior.save(run/'B/feature_audit.csv',features)
    prior.atomic_json(run/'B/feature_spec.json',dict(tdplus_shape=[20,16],
        layout=['RMS','MAV','WL','ZC','SSC','WAMP','log_RMS_difference','[relative_RMS,log_total_RMS]'],
        normalizer='TD+ by train target/subwindow occurrence; raw and threshold by unique physical subwindow',
        threshold_percentiles=[95,25],epsilon_factor=1e-6,raw_shape=[20,20,2],seed_and_source=CFG))
    (run/'B/am_spec.md').write_text(
        '# AM-BiLSTM 状态\n\n项目、下载目录和文档目录未发现指导书指定的 AM-BiLSTM 规范。'
        'A2、B2、B3、B4 暂停，待核对原文及实现。\n',encoding='utf-8')
    prior.atomic_json(run/'data_audit.json',dict(data_config_sha256=data['source_dataset_config_sha256'],
        common_manifest_sha256=prior.sha256(ctx[0]/'data/window_common_manifest.json'),
        source_audit_sha256=prior.sha256(prior.SRC/'audit.json'),splits=SPLITS,subjects=CFG['subjects'],
        absolute_history_ms=600,archive_rows=len(verified),test_access=False))


def read_cache(cache, person):
    folder = cache/person
    return (prior.read_json(folder/'meta.json'), *[dict(np.load(folder/f'{split}.npz')) for split in SPLITS])
