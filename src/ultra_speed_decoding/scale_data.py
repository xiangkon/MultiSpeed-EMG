"""Stage III common-grid audit and split-local feature cache."""
import csv
from itertools import chain, islice, combinations
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.signal import butter, sosfiltfilt, savgol_filter
from . import window_round1 as window
from .mapping_protocol import ROOT, SPEEDS, read_json, context, load, audit_subject, combine, plans, keys, sha256
from .mapping_stage2 import completed, task_path, plan_file, atomic_json
from .window_common import extract_amplitude_features
from src.visualization.ultra import COORDINATES

SPEC = read_json(ROOT/'configs/ultra_speed_decoding/scale_stage3.json')
OLD = ROOT/SPEC['archive']
M = read_json(OLD/'manifest.json')
BASE = M['base']
PEOPLE = M['spec']['subjects']
Q = BASE['network']['target_scale_rad_s']
OUT = ROOT/'outputs/ULTra-MoCap/scale_stage3'
# PyWavelets db7.dec_lo in analysis order.
H = np.array([.00035371379997452024,-.0018016407040474908,.0004295779729213665,
              .01255099855609984,-.01657454163066688,-.03802993693501441,
              .08061260915108308,.07130921926683026,-.22403618499387498,
              -.14390600392856498,.4697822874051931,.7291320908462351,
              .3965393194819173,.07785205408500918])
G = H
for stride in (2,4,8):
    kernel = np.zeros(13*stride+1)
    kernel[::stride] = H
    G = np.convolve(G,kernel)


def dwt(raw):
    return np.einsum('ntck,k->ntc',np.lib.stride_tricks.sliding_window_view(
        abs(raw),196,axis=1)[:,12::16],G[::-1])


def test_filter():
    x = np.random.default_rng(31).normal(size=(3,400,2))
    x[0] = 1
    x[1] = 0
    x[1,[12,399],:] = 1
    a = abs(x[:,12:])  # right-align the decimation grid to sample 399
    for _ in range(4):
        a = np.einsum('ntck,k->ntc',np.lib.stride_tricks.sliding_window_view(a,14,axis=1)[:,::2],H[::-1])
    assert len(G)==196 and a.shape==(3,13,2)
    np.testing.assert_allclose(a,dwt(x),atol=1e-12)
    np.testing.assert_allclose(a[0],4,atol=1e-10)


def segment(path,start,count,rate):
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader = csv.reader(f)
        header,first = next(reader),next(reader)
        if rate==100:
            first_tick = round(float(first[0])*100)
            cols = [0,header.index(COORDINATES[3])]
        else:
            first_tick = (int(float(first[0]))-1)*20+int(float(first[1]))
            cols = range(4)
        offset = start-first_tick
        rows = islice(chain([first],reader),offset,offset+count)
        arr = np.array([[float(r[i]) for i in cols] for r in rows])
    ticks = arr[:,0]*100 if rate==100 else (arr[:,0]-1)*20+arr[:,1]
    np.testing.assert_allclose(ticks,start+np.arange(count),rtol=0,atol=1e-6)
    return arr[:,1:] if rate==100 else arr[:,2:]


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def stats(x):
    return dict(mean=x.mean(),sd=x.std(),rms=rms(x),minimum=x.min(),maximum=x.max(),
                **{f'p{i}':np.percentile(x,i) for i in (1,5,25,50,75,95,99)})


def adjacent(d):
    return np.flatnonzero((np.diff(d['tick'])==2)&(np.diff(d['cycle_in_split'])==0))


def pair_plan(parts,seed):
    rng = np.random.default_rng([seed,304])
    rows = []
    for j,s in enumerate(SPEEDS):
        ends = adjacent(parts[s])+sum(len(parts[t]['y']) for t in SPEEDS[:j])
        draw = rng.choice(ends,(5000,11))
        rows.append(draw)
    counts = np.arange(3)[None,:] == ((np.arange(5000)+2)%3)[:,None]
    start = np.concatenate(rows,1)[(np.arange(11)<(11-counts)[:,:,None]).reshape(5000,33)].reshape(5000,32)
    return np.stack((start,start+1),-1).reshape(5000,64)


def prepare(run):
    test_filter()
    ctx = context(M['spec'])
    data = read_json(ctx[1]['dataset_manifest'])
    cfg = data['config']
    assert (cfg['label_smoothing_frames'],cfg['label_polynomial_order'],cfg['bandpass_order'])==(21,3,4)
    sos = butter(4,cfg['bandpass_hz'],fs=2000,btype='bandpass',output='sos')
    audit,labels,overlap,kin,features = [],[],[],[],[]
    for person in PEOPLE:
        folder = run/person
        folder.mkdir()
        tr,va,scaler = load(ctx,person)
        audit.extend(audit_subject(ctx,person,tr,va,scaler))
        bounds = ctx[2]['speed_bins'][person]
        for seed in (0,1):
            ref = next(r for r in M['E0'] if r['subject']==person and r['seed']==seed)
            for f,h in ref['files'].items():
                assert sha256(ROOT/ref['source']/f)==h
            for phase in ('D','D1N'):
                record = completed(task_path(OLD,phase,person,seed))
                for row in record['rows']:
                    assert row['initialization_sha256']==ref['initialization_sha256'] and row['steps']==5000
            plan,_ = plans(tr,BASE,seed)
            with np.load(plan_file(OLD,person,seed)) as saved:
                for k,v in plan.items():
                    np.testing.assert_array_equal(saved[k],v)
            pairs = pair_plan(tr,seed)
            np.savez(folder/f'pairs{seed}.npz',indices=pairs,exposure=np.bincount(pairs.ravel(),minlength=len(combine(tr)['y'])))
        for split,parts in [('train',tr),('validation',va)]:
            merged = combine(parts)
            with np.load(OLD/'sampling'/person/f'{split}_keys.npz') as old:
                for k,v in keys(merged).items():
                    np.testing.assert_array_equal(old[k],v)
            for s,d in parts.items():
                scope = data['scope'][person][s]
                a = scope['splits'][split]
                prefix = Path(data['data_root'])/person/'Elbow Flexion'
                file = scope['trial']+'.csv'
                start = round(a['start_time']*100)
                angle = np.deg2rad(segment(prefix/'Processed IK'/file,start,a['ik_segment_samples'],100)[:,0])
                idx = d['tick'].astype(int)-start
                d['angle'] = angle[idx]
                vel = savgol_filter(angle,21,3,deriv=1,delta=.01)
                np.testing.assert_allclose(vel[idx],d['y'],rtol=0,atol=1e-9)
                i = adjacent(d)
                r = np.diff(d['angle'])[i]/.02-(d['y'][i]+d['y'][i+1])/2
                smoothed = savgol_filter(angle,21,3)[idx]
                rs = np.diff(smoothed)[i]/.02-(d['y'][i]+d['y'][i+1])/2
                tag = dict(subject=person,split=split,trial=s)
                kin.append(dict(**tag,n=len(i),ratio=rms(r)/rms(d['y']),sg_ratio=rms(rs)/rms(d['y']),**stats(r)))
                emg = segment(prefix/'EMG'/file,start*20,a['emg_segment_samples'],2000)
                signal = sosfiltfilt(sos,emg*1e6,axis=0)
                end = idx*20
                assert end.min()>=400 and end.max()<=len(signal)
                raw = signal[end[:,None]-np.arange(400,0,-1)]
                td = extract_amplitude_features(signal,(end[:,None]-20*np.arange(20,0,-1)).ravel(),20)
                np.testing.assert_allclose(td.reshape(-1,20,3,2).transpose(0,2,3,1),d['x'],atol=1e-7,rtol=1e-8)
                begin = perf_counter()
                d['dwt'] = dwt(raw)
                duration = perf_counter()-begin
                if s=='slow' and split=='validation':
                    np.save(folder/'timing.npy',raw[:100])
                features.append(dict(**tag,raw_mean=raw.mean(),raw_sd=raw.std(),rect_mean=abs(raw).mean(),
                                     rect_sd=abs(raw).std(),coef_mean=d['dwt'].mean(),coef_sd=d['dwt'].std(),
                                     us=1e6*duration/len(raw)))
                for field,x in [('angle',d['angle']),('speed',d['y']),('abs_speed',abs(d['y']))]:
                    labels.append(dict(**tag,field=field,n=len(x),span=np.ptp(x),**stats(x)))
            theta,coef = [np.concatenate([parts[s][key] for s in SPEEDS]) for key in ('angle','dwt')]
            if split=='train':
                lo,hi = coef.min((0,1)),coef.max((0,1))
                center = float(np.mean([tr[s]['angle'].mean() for s in SPEEDS]))
                sigma = np.array([rms(tr[s]['y']) for s in SPEEDS])
                qt = rms(np.array([rms(tr[s]['angle']-center) for s in SPEEDS]))
                nodes = bounds['low_upper_rad_s']*np.expm1(np.linspace(0,np.log1p(1.1*max(abs(merged['y']))/bounds['low_upper_rad_s']),41))
                meta = dict(scaler=scaler,bounds=bounds,center=center,qt=qt,sigma=sigma.tolist(),
                            theta_rms=[rms(tr[s]['angle']-center) for s in SPEEDS],
                            nodes=np.r_[-nodes[:0:-1],nodes].tolist(),lo=lo.tolist(),hi=hi.tolist(),
                            range95=float(np.diff(np.percentile(theta,[5,95]))[0]))
            meta[split+'_overrun'] = ((coef<lo)|(coef>hi)).mean((0,1)).tolist()
            meta[split+'_outside'] = float((abs(merged['y'])>nodes[-1]).mean())
            norm = np.divide(coef-lo,hi-lo,out=np.zeros_like(coef),where=hi>lo)
            np.savez(folder/f'{split}.npz',**merged,theta=theta,dwt=norm)
            for field in ['angle','y','abs_speed']:
                def values(d):
                    return abs(d['y']) if field=='abs_speed' else d[field]
                edges = np.histogram_bin_edges(np.concatenate([values(tr[s]) for s in SPEEDS]),SPEC['histogram_bins'])
                edges[[0,-1]] = [-np.inf,np.inf]
                hist = {s:np.histogram(values(parts[s]),edges)[0]/len(parts[s]['y']) for s in SPEEDS}
                for s,t in combinations(SPEEDS,2):
                    overlap.append(dict(subject=person,split=split,field=field,pair=s+'-'+t,
                                        overlap=np.minimum(hist[s],hist[t]).sum(),ratio=rms(values(parts[t]))/rms(values(parts[s]))))
        atomic_json(folder/'meta.json',meta)
        print(person,'max train residual ratio',max(x['ratio'] for x in kin if x['subject']==person and x['split']=='train'),flush=True)
    for key,rows in dict(audit=audit,labels=labels,overlap=overlap,kin=kin,features=features).items():
        window.td.csv_table(run/(key+'.csv'),rows)
    v = [r for r in audit if r['split']=='validation']
    assert sum(r['windows'] for r in audit if r['split']=='train')==19265
    assert [sum(r[k] for r in v) for k in ('windows','bin0','bin1','bin2','bin3','within','pairs')]==[5538,551,1566,1633,1788,1285,1302]
    assert sum(r['bin1'] for r in v if r['trial']=='slow')==597
    assert all(r['ratio']<=.2 or r['sg_ratio']<.2 for r in kin if r['split']=='train')
    atomic_json(run/'audit.json',dict(spec=SPEC,archive_sha256=sha256(OLD/'manifest.json'),base=BASE,
                filter=cfg,files={str(p.relative_to(run)):sha256(p) for p in run.glob('*/*') if p.is_file()}))
