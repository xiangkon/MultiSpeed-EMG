"""Evaluate completed stage III fits on the frozen validation domain."""
import argparse
import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from .scale_data import (OUT, OLD, ROOT, SPEC, PEOPLE, M, SPEEDS, context, read_json, task_path, plan_file,
                         completed, rms, sha256, extract_amplitude_features, dwt, atomic_json)
from .scale_training import inputs, model_for, gpu, torch, setup
from .mapping_evaluation import (groups, metrics, event_metrics, paired_windows, local,
                                 kinematics, save, mean, motion_states)

ARCHIVE = {'F-S':'D1N','F-Sfull':'D0','D1':'D1','F-B':'D2'}
SCREEN = ['W200','M1-TD','M1-DWT','M2','M3','M4-PairBase','M4','L4-Base']
PRIOR = ROOT/'outputs/ULTra-MoCap/cross_speed_representation_diagnosis_stage1/stage1_v1_20261216_215650'


def sources(run,person,seed,valid,subset,tables,joint=None):
    ref = next(r for r in M['E0'] if r['subject']==person and r['seed']==seed)
    if joint:
        for file,h in ref['files'].items():
            assert sha256(ROOT/ref['source']/file)==h
    with np.load(ROOT/ref['source']/'validation_predictions.npz') as old:
        for k,v in [('trial_id','trial_id'),('cycle_in_split','cycle_in_split'),('ik_tick','tick'),
                    ('actual_rad_s','y'),('speed_bin','speed_bin')]:
            np.testing.assert_array_equal(old[k],valid[v])
        yield 'W200','equal',old['predicted_rad_s']
    for name,model in (ARCHIVE.items() if not joint else []):
        path = task_path(OLD,'D1N' if model=='D1N' else 'D',person,seed)
        assert completed(path)
        for rule in (['slow','equal','endpoint'] if model=='D2' else ['slow','endpoint']):
            with np.load(path/model/(rule+'_validation.npz')) as old:
                for k in ['tick','trial','cycle_in_split','y','speed_bin']:
                    np.testing.assert_array_equal(old[k],valid[k])
                yield name,rule,old['predicted_rad_s']
    for name in subset:
        path = (joint if name=='M2+L4' else run)/name/person/f'seed_{seed}'
        info = completed(path)
        assert info['steps']==5000
        if name=='M2+L4':
            base = completed(run/'M2'/person/f'seed_{seed}')
            assert all(info[k]==base[k] for k in ('initial','plan','plan_sha256','parameters'))
        with (path/'validation_mse.csv').open(encoding='utf-8-sig') as f:
            history = list(csv.DictReader(f))
        assert [int(r['step']) for r in history]==list(range(50,5001,50))
        row = {k:v for k,v in info.items() if k not in ('files','selection')}
        table = run/person/f'pairs{seed}.npz' if name.startswith('M4') else plan_file(OLD,person,seed)
        assert sha256(table)==info['plan_sha256']
        with np.load(path/'optimization.npz') as z:
            assert z['exposure'].sum()==z['sizes'].sum()
            with np.load(table) as schedule:
                draws = schedule[info['plan']]
                used = draws[np.arange(64)<z['sizes'][:,None]]
                np.testing.assert_array_equal(np.bincount(used,minlength=len(z['exposure'])),z['exposure'])
                if name.startswith('M4'):
                    np.testing.assert_array_equal(schedule['exposure'],z['exposure'])
            row.update({k:z[k].mean() for k in z.files if k not in ('exposure','sizes')})
        tables['fits'].append(row)
        for rule,step in info['selection'].items():
            if rule!='endpoint':
                scores = [np.mean([float(r[s]) for s in (SPEEDS if rule=='equal' else ['slow'])]) for r in history]
                assert step==50*(1+np.argmin(scores))
            with np.load(path/(rule+'.npz')) as z:
                for k in ['trial','tick']:
                    np.testing.assert_array_equal(z[k],valid[k])
                p = z['prediction'].astype(float)
                y = valid['theta' if name.startswith('G') else 'y']
                for s in SPEEDS:
                    at = valid['trial']==s
                    np.testing.assert_allclose(np.mean((p[at]-y[at])**2),float(history[step//50-1][s]),rtol=1e-5,atol=1e-7)
                if rule=='equal' and name=='M3':
                    row['entropy'] = z['entropy'].mean()
                if rule=='equal' and name=='M4':
                    row['angle_rmse'] = rms(z['angle']-valid['theta'])
                yield name,rule,p


def angle_metrics(y,p,scale):
    err = p-y
    if not len(err):
        return dict(n=0)
    return dict(n=len(y),rmse=rms(err),degrees=np.rad2deg(rms(err)),mae=mean(abs(err)),
                mae_deg=np.rad2deg(mean(abs(err))),denominator=scale,nrmse=rms(err)/scale,
                cc=np.corrcoef(y,p)[0,1] if len(y)>1 and min(y.std(),p.std())>0 else np.nan)


def evaluate(run,subset,joint=None):
    data = read_json(context(M['spec'])[1]['dataset_manifest'])
    prior = read_json(PRIOR/'manifest.json')
    tables = defaultdict(list)
    for person in PEOPLE:
        meta = read_json(run/person/'meta.json')
        train,valid = [dict(np.load(run/person/(s+'.npz'))) for s in ('train','validation')]
        for seed in (0,1):
            with np.load(run/person/f'pairs{seed}.npz') as plan:
                a,b = plan['indices'][:,::2],plan['indices'][:,1::2]
                for field in ['trial','cycle_in_split']:
                    np.testing.assert_array_equal(train[field][a],train[field][b])
                assert np.all(train['tick'][b]-train['tick'][a]==2)
                counts = np.stack([(train['trial'][a]==s).sum(1) for s in SPEEDS],1)
                assert np.all(np.sort(counts,axis=1)==[10,11,11])
        angle,accel,straight,events = kinematics(person,valid,data)
        np.testing.assert_allclose(angle,valid['theta'],atol=1e-10)
        pairs = paired_windows(valid,angle,accel,prior['thresholds'][person+'/W200/all'])
        boundaries = np.quantile(abs(train['y'][train['speed_bin']>0]),np.arange(1,10)/10)
        bins = np.digitize(abs(valid['y']),boundaries)
        theta_bin = np.digitize(angle,np.quantile(train['theta'],np.arange(1,5)/5))
        common = dict(groups(valid,straight))
        away = np.zeros(len(angle),bool)
        for s in SPEEDS:
            at = common[s]
            t = valid['time'][at]
            _,turn,uncertain = motion_states(t,valid['y'][at],valid['speed_bin'][at],.2)
            away[at] = ~uncertain & ~np.any(abs(t[:,None]-turn)<=.2+1e-8,axis=1)
        angle_groups = dict(common)
        for label,at in [('flexion',valid['y']>0),('extension',valid['y']<0),('nonturn',away)]+[
                ('angle'+str(b),theta_bin==b) for b in range(5)]:
            angle_groups[label] = at
            angle_groups['slow_'+label] = at & common['slow']
        for seed in (0,1):
            for name,rule,p in sources(run,person,seed,valid,subset,tables,joint):
                tag = dict(subject=person,seed=seed,model=name,rule=rule)
                if name.startswith('G'):
                    for group,at in angle_groups.items():
                        tables['angle'].append(dict(**tag,group=group,**angle_metrics(angle[at],p[at],meta['range95'])))
                    continue
                for group,at in common.items():
                    row = metrics(valid,p,group,at)
                    if group in SPEEDS:
                        row.update(event_metrics(valid,p,at,events[group]))
                    tables['speed'].append(dict(**tag,group=group,**row))
                for group,indices in pairs.items():
                    a,b = indices.T
                    x = np.diff(abs(valid['y'][indices]),axis=1).ravel()
                    z = (abs(p[b])-abs(p[a]))*np.sign(x)
                    slope = np.dot(z,abs(x))/np.dot(x,x) if len(x) else np.nan
                    tables['local'].append(dict(**tag,group=group,**local(valid,p,indices),slope=slope,
                                              residual=rms(z-slope*abs(x)) if len(x) else np.nan))
                for b in range(10):
                    at = (bins==b)&(valid['speed_bin']>0)
                    tables['calibration'].append(dict(**tag,group=str(b),n=int(at.sum()),
                        lower=boundaries[b-1] if b else 0,upper=boundaries[b] if b<9 else np.nan,
                        actual=mean(abs(valid['y'][at])),predicted=mean(abs(p[at]))))
        print('checked',person,flush=True)
    assert sum(r['n'] for r in tables['local'] if r['model']=='W200' and r['seed']==0 and r['group']=='low')==1714
    return tables


def summarize(tables):
    arrays = {}
    for key in ['speed','angle','local','calibration']:
        for r in tables[key]:
            for field,v in r.items():
                if field in ('subject','seed','model','rule','group'):
                    continue
                k = (key,r['model'],r['rule'],r['group'],field)
                arrays.setdefault(k,np.full((6,2),np.nan))[PEOPLE.index(r['subject']),r['seed']] = v
    def avg(a):
        return np.mean(a[np.isfinite(a)]) if np.isfinite(a).any() else np.nan
    for (kind,n,r,g,f),a in arrays.items():
        m = a.mean(1)
        tables['means'].append(dict(kind=kind,model=n,rule=r,group=g,field=f,n=int(np.isfinite(m).sum()),
                                    seed0=avg(a[:,0]),seed1=avg(a[:,1]),value=avg(m)))
    rng = np.random.default_rng(31217)
    samples = rng.integers(0,6,(10000,6))
    for (kind,n,r,g,f),a in arrays.items():
        if kind not in ('speed','angle') or f not in ('rmse','nrmse','rje','turn_miss','bias','wrong'):
            continue
        if g not in ('overall','slow','normal','fast','slow_low','low','medium','high','stationary','nonturn_low'):
            continue
        refs = []
        if n=='M2+L4':
            refs = ['W200','M2','L4-Base']
        elif n in SCREEN[1:] and r=='equal':
            refs = ['W200','L4-Base']
            if n=='M4':
                refs.append('M4-PairBase')
            if n=='M1-DWT':
                refs.append('M1-TD')
        if n.startswith(('F-','G-')):
            refs = [n[0]+v for v in ['-S','-Sfull','-B','-W']]
            if n.startswith('F'):
                refs.append('D1')
        for ref in refs:
            if n==ref or (ref.endswith(('-S','-Sfull')) or ref=='D1') and g not in ('slow','slow_low'):
                continue
            rule = 'slow' if r=='equal' and (ref.endswith(('-S','-Sfull')) or ref=='D1') else r
            b = arrays.get((kind,ref,rule,g,f))
            if b is None or not np.isfinite(a-b).all():
                continue
            delta = a-b
            d = delta.mean(1)
            lo,hi = np.quantile(d[samples].mean(1),[.025,.975])
            tables['paired'].append(dict(model=n,rule=r,ref=ref,ref_rule=rule,group=g,field=f,
                value=a.mean(),base=b.mean(),delta=d.mean(),relative=d.mean()/b.mean() if b.mean() else np.nan,
                lower=lo,upper=hi,dz=d.mean()/d.std(ddof=1) if d.std() else np.nan,
                decrease=int(sum(d<0)),increase=int(sum(d>0)),seed0=delta[:,0].mean(),seed1=delta[:,1].mean(),
                **dict(zip(PEOPLE,d))))
    return arrays


def screening(arrays,models=SCREEN[1:]):
    rows = []
    for name in models:
        extra = {'M4':['M4-PairBase'],'M2+L4':['M2','L4-Base']}
        for base in ['W200']+extra.get(name,[]):
            row = dict(model=name,ref=base)
            for g,f in [('slow','rmse'),('low','nrmse'),('low','rmse'),('normal','rmse'),
                        ('fast','rmse'),('medium','rmse'),('high','rmse'),('stationary','rmse'),
                        ('low','rje'),('slow','turn_miss'),('overall','rmse')]:
                key = g+'_'+f
                a,b = [arrays['speed',n,'equal',g,f] for n in [name,base]]
                assert np.isfinite(a+b).all()
                row[key] = 100*(a-b).mean()/(1 if f=='turn_miss' else b.mean())
                row[key+'_n'] = int(((a-b).mean(1)<0).sum())
            row['benefit'] = any(row[k]<=-5 and row[k+'_n']>=4 for k in ['slow_rmse','low_nrmse'])
            row['violations'] = ','.join(k for k in ['low_rmse','normal_rmse','fast_rmse','medium_rmse',
                'high_rmse','stationary_rmse','low_rje','slow_turn_miss'] if row[k]>(0 if k=='low_rmse' else 5))
            row['passed'] = row['benefit'] and not row['violations']
            rows.append(row)
    return rows


@torch.no_grad()
def timing(run,models=SCREEN,joint=None):
    setup('cuda')
    person = PEOPLE[0]
    folder = run/person
    meta = read_json(folder/'meta.json')
    raw = np.load(folder/'timing.npy')
    vx = dict(np.load(folder/'validation.npz'))
    def clock(fn,sync):
        times = []
        for i in range(120):
            if sync:
                torch.cuda.synchronize()
            start = perf_counter_ns()
            fn(i%100)
            if sync:
                torch.cuda.synchronize()
            times.append((perf_counter_ns()-start)/1000)
        return np.percentile(times[20:],[50,95])
    td = clock(lambda i:extract_amplitude_features(raw[i],np.arange(0,400,20),20),False)
    wave = clock(lambda i:dwt(raw[i:i+1]),False)
    rows = []
    for name in models:
        net,count = model_for(name,meta,person,0)
        if name!='W200':
            checkpoint = (joint if name=='M2+L4' else run)/name/person/'seed_0/equal.pt'
        else:
            ref = next(r for r in M['E0'] if r['subject']==person and r['seed']==0)
            checkpoint = ROOT/ref['source']/'model.pt'
        state = torch.load(checkpoint,map_location='cpu',weights_only=True)
        net.load_state_dict(state['state_dict'])
        net.cuda().eval()
        x = inputs(vx,name,meta)
        nodes = gpu(meta['nodes'])
        def predict(i):
            y = net(x[i:i+1])
            return y.softmax(1)@nodes if name=='M3' else y
        a,b = clock(predict,True)
        c,d = wave if name=='M1-DWT' else td
        rows.append(dict(model=name,parameters=count,network50=a,network95=b,feature50=c,feature95=d))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--joint',action='store_true',help='Evaluate a separate M2+L4 follow-up run')
    args = parser.parse_args()
    run = OUT/args.run
    joint = run if args.joint else None
    names = SPEC['standard']+SPEC['exclusive']
    if joint:
        manifest = read_json(joint/'manifest.json')
        run = OUT/manifest['source']
        assert manifest['audit']==sha256(run/'audit.json')
        names = ['M2','L4-Base','M2+L4']
        if args.partial:
            parser.error('Joint evaluation requires the complete paired design')
    if args.partial:
        names = [n for n in names if all((run/n/p/f'seed_{s}/result.json').exists() for p in PEOPLE for s in (0,1))]
    audit = read_json(run/'audit.json')
    for path,h in audit['files'].items():
        assert sha256(run/path)==h
    tables = evaluate(run,names,joint)
    arrays = summarize(tables)
    for n in ['W200',*([] if joint else ARCHIVE),*names]:
        r = 'endpoint' if n.startswith(('F','G','D')) else 'equal'
        kind = 'angle' if n.startswith('G') else 'speed'
        print(n,*[round(arrays[kind,n,r,g,'rmse'].mean(),5) for g in ['slow','slow_low','normal','fast','low','high','overall']])
    if not args.partial:
        tables['screening'] = screening(arrays,['M2+L4'] if joint else SCREEN[1:])
        tables['timing'] = timing(run,['W200',*names] if joint else SCREEN,joint)
        folder = (joint or run)/'evaluation'/datetime.now().strftime('%Y%m%d_%H%M%S')
        folder.mkdir(parents=True)
        for k,v in tables.items():
            if v:
                save(folder,k,v)
        atomic_json(folder/'manifest.json',dict(code=sha256(Path(__file__)),
                    groups=names,bootstrap=10000,counts={k:len(v) for k,v in tables.items()}))
        print(folder)


if __name__=='__main__':
    main()
