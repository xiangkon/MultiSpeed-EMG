"""Development-only evaluation and frozen readout diagnostics."""
from collections import defaultdict
import argparse
import csv
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from sklearn.linear_model import Ridge
from .stage4 import (SRC, OLD, PEOPLE, SPEEDS, DEST, M, CFG, make, tensor, field, scales, decode,
                     torch, setup, archived, completed, read_json, context, atomic_json, sha256, stamp, gpu)
from .scale_evaluation import PRIOR
from .scale_data import extract_amplitude_features
from .mapping_evaluation import kinematics, rms
from .stage4_metrics import masks, measure, aggregate, assess, compare, store_tables
from .mapping_stage2 import exclusive


def scale_errors(tables,tag,d,r,kh,k,rawlog=None):
    y = d['y']
    e1,e2 = k*(r-y/k),(kh-k)*r
    np.testing.assert_allclose((kh*r-y)**2,e1**2+e2**2+2*e1*e2,atol=1e-9)
    for g in [*SPEEDS,'overall']:
        at = d['trial']==g if g!='overall' else np.ones(len(y),bool)
        err = np.log(kh[at])-np.log(k[at])
        tables['scale'].append(dict(**tag,group=g,log_mae=np.mean(abs(err)),log_rmse=rms(err),
            relative=np.mean(abs(kh[at]/k[at]-1)),bias=np.mean(kh[at]-k[at]),sd=kh[at].std(),
            clipped=np.mean(abs(rawlog[at]-np.log(kh[at]))>1e-9) if rawlog is not None else 0.,
            regression=np.mean(e1[at]**2),reconstruction=np.mean(e2[at]**2),cross=2*np.mean(e1[at]*e2[at]),
            mse=np.mean((kh[at]*r[at]-y[at])**2)))


@torch.no_grad()
def features(n,path,tr,va,meta,a,s):
    model,_ = make(n,meta,a,s)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict'])
    model.cuda().eval()
    result = []
    for d in (tr,va):
        hidden = []
        layer = model.dropout if n=='F-N' else model.head
        hook = layer.register_forward_pre_hook(lambda _,args:hidden.append(args[0].detach()))
        x = tensor(n,d,meta)
        raw = torch.cat([model(chunk) for chunk in x.split(256)])[:,0].cpu().numpy().astype(float)
        hook.remove()
        z = torch.cat(hidden).cpu().numpy().astype(float)
        assert z.shape==(len(raw),64 if n=='F-N' else 80)
        result.append((z,raw))
    return result


def probe(root,tr,va,a,meta,p,s,run):
    weights = np.select([tr['trial']==t for t in SPEEDS],[len(tr['y'])/(3*sum(tr['trial']==t)) for t in SPEEDS])
    np.testing.assert_allclose(weights.sum(),len(tr['y']))
    target = np.log(field(tr,a))
    k = field(va,a)
    archive = {}
    def ridge(label,x,v):
        mu,sd = x.mean(0),x.std(0)
        sd = np.where(sd>1e-10,sd,1.)
        fit = Ridge(alpha=CFG['probe_alpha'],solver='cholesky').fit((x-mu)/sd,target,sample_weight=weights)
        for key,value in dict(mu=mu,sd=sd,coef=fit.coef_,intercept=fit.intercept_).items():
            archive[label+'_'+key] = value
        return fit.predict((v-mu)/sd)
    td = ridge('TD',tr['x'].reshape(len(target),-1),va['x'].reshape(len(k),-1))
    for n in ('H1','F-N'):
        path = run/'H1'/p/f'seed_{s}' if n=='H1' else archived(n,p,s)
        assert completed(path)
        (x,_),(v,r) = features(n,path/'equal.pt',tr,va,meta,a,s)
        np.testing.assert_allclose(r*k,np.load(path/'equal.npz')['prediction'],rtol=2e-6,atol=2e-6)
        raw = ridge(n,x,v)
        archive[n+'_log'] = raw
        archive[n+'_r'] = r
        for label,log in [('one',np.zeros_like(k)),('geo',np.full_like(k,a['mu'])),('TD',td),('Z',raw),
                          ('unclipped',raw),('TD_raw',td),('oracle',np.log(k))]:
            kh = np.exp(log if label in ('unclipped','TD_raw') else np.clip(log,a['lo'],a['hi']))
            yield n+'_'+label,r,kh,log
    np.savez_compressed(root/f'{p}_{s}.npz',td=td,**archive)


def read_np(path,va):
    with np.load(path) as z:
        for key in ('trial','tick'):
            np.testing.assert_array_equal(z[key],va[key])
        if 'cycle' in z:
            np.testing.assert_array_equal(z['cycle'],va['cycle_in_split'])
        return z['prediction'].astype(float),z['raw'].astype(float) if 'raw' in z else None


def evaluate(run,root,early=False):
    tables = defaultdict(list)
    data = read_json(context(M['spec'])[1]['dataset_manifest'])
    limits = read_json(PRIOR/'manifest.json')['thresholds']
    probes = root/'probes'
    probes.mkdir()
    for p in PEOPLE:
        meta = read_json(SRC/p/'meta.json')
        tr,va = [dict(np.load(SRC/p/(part+'.npz'))) for part in ('train','validation')]
        a = scales(tr,meta)
        k = field(va,a)
        angle,accel,_,events = kinematics(p,va,data)
        regions = masks(va,tr,angle,accel,limits[p+'/W200/all'])
        for s in (0,1):
            def tag(n,r='equal'):
                return dict(subject=p,seed=s,model=n,rule=r)
            def score(n,r,pred):
                measure(tables,tag(n,r),va,pred,regions,events,n.startswith('K'))
            if early or not (run/'H0').exists():
                for n,r,kh,raw in probe(probes,tr,va,a,meta,p,s,run):
                    scale_errors(tables,tag(n),va,r,kh,k,raw)
                    score(n,'equal',kh*r)
            if early:
                continue
            for n in CFG['replay']+['L4-Base']:
                path = archived(n,p,s)
                if n=='W200':
                    pred = np.load(path/'validation_predictions.npz')['predicted_rad_s']
                else:
                    pred,_ = read_np(path/'equal.npz',va)
                score(n,'equal',pred)
            for n in CFG['development']+CFG['replay']:
                path = run/n/p/f'seed_{s}'
                info = completed(path)
                assert info['steps']==5000
                row = {k:v for k,v in info.items() if k not in ('selection','files')}
                with np.load(path/'training.npz') as series:
                    for key in series.files:
                        if key!='exposure':
                            row[key] = series[key].mean()
                    assert series['exposure'].sum()==series['sizes'].sum()
                    row['early_loss'] = series['loss'][:500].mean()
                    row['late_loss'] = series['loss'][-500:].mean()
                with (path/'validation.csv').open(encoding='utf-8-sig') as f:
                    hist = list(csv.DictReader(f))
                assert len(hist)==100
                for rule,step in info['selection'].items():
                    if rule!='endpoint':
                        trials = ['slow'] if rule=='slow' else SPEEDS
                        assert step==50*(1+np.argmin([np.mean([float(h[t]) for t in trials]) for h in hist]))
                    row['step_'+rule] = step
                    pred,raw = read_np(path/(rule+'.npz'),va)
                    for t in SPEEDS:
                        at = va['trial']==t
                        np.testing.assert_allclose(np.mean((pred[at]-va['y'][at])**2),float(hist[step//50-1][t]),rtol=1e-5,atol=1e-7)
                    if n in CFG['replay'] and rule=='equal':
                        old = archived(n,p,s)
                        cnn = n=='W200'
                        ref = np.load(old/('validation_predictions.npz' if cnn else 'equal.npz'))
                        row['replay_diff'] = float(np.max(abs(pred-ref['predicted_rad_s' if cnn else 'prediction'])))
                        ck = torch.load(old/('model.pt' if cnn else 'equal.pt'),map_location='cpu',weights_only=True)
                        fresh = torch.load(path/'equal.pt',map_location='cpu',weights_only=True)
                        row['same_weights'] = all(torch.equal(v,fresh['state_dict'][key]) for key,v in ck['state_dict'].items())
                        continue
                    score(n,rule,pred)
                    if rule=='equal' and n in ('H2','H3'):
                        kh = np.exp(raw[:,1])
                        if n=='H2':
                            scale_errors(tables,tag(n),va,raw[:,0],kh,k)
                            score('H2_oracle','equal',raw[:,0]*k)
                        else:
                            for g,at in regions[0].items():
                                if g in (*SPEEDS,'overall'):
                                    err = raw[at,1]-np.log(k[at])
                                    tables['scale'].append(dict(**tag(n),group=g,log_mae=np.mean(abs(err)),log_rmse=rms(err),
                                        relative=np.mean(abs(kh[at]/k[at]-1)),bias=np.mean(kh[at]-k[at]),sd=kh[at].std()))
                    if rule=='equal' and n.startswith('I'):
                        z = raw[:,0]*a['sz']/M['base']['network']['target_scale_rad_s']
                        y = va['y']
                        row['inverse_error'] = max(abs(np.sign(z)*a['c']*np.expm1(abs(z))-pred))
                        row['z_rmse'] = rms(z-np.sign(y)*np.log1p(abs(y)/a['c']))
                        row['max_abs_z'] = max(abs(z))
                tables['fits'].append(row)
        print('validated',p,flush=True)
    return tables


def contrasts(tables,arrays):
    for n in ['H1','H2','H3','I1','I2','I3','I4','J1','J2','H2_oracle','F-N_Z','H1_Z','M2+L4']:
        primary = 'W200' if n in ('I3','I4','F-N_Z','M2+L4') else 'M2'
        refs = [primary,'W200','M2','L4-Base','M2+L4']
        if n=='H2':
            refs += ['H3','H2_oracle']
        if n in ('I2','I4'):
            refs += ['I1' if n=='I2' else 'I3']
        if n.endswith('_Z'):
            refs += [n[:-1]+v for v in ('geo','one','oracle','TD')]
        for ref in dict.fromkeys(refs):
            if n!=ref:
                assess(tables,arrays,PEOPLE,n,ref,screen=n in ['H2','H3','I1','I2','I3','I4','M2+L4'] and ref in ('M2','W200'))
    for rule in ('endpoint','slow','equal'):
        for group in ('slow.rmse','slow_low.rmse'):
            for i,n in enumerate(CFG['replay']):
                mixed = arrays['metrics',n,rule,group]
                single = 'endpoint' if rule=='endpoint' else 'slow'
                full,match = [arrays['metrics','K'+str(2*i+j),single,group] for j in (1,2)]
                if i==0:
                    ref = mixed-match
                    base = mixed
                for label,a,b in [('full',mixed,full),('match',mixed,match),('shrink',ref,mixed-match),('mixed_vs_W200',mixed,base)]:
                    tables['K'].append(dict(model=n,rule=rule,metric=group,comparison=label,**compare(a,b,PEOPLE)))
                for j,p in enumerate(PEOPLE):
                    for s in (0,1):
                        tables['K_detail'].append(dict(model=n,rule=rule,metric=group,subject=p,seed=s,mixed=mixed[j,s],
                            full=full[j,s],matched=match[j,s],d_full=(mixed-full)[j,s],d_match=(mixed-match)[j,s],
                            shrink=(ref-mixed+match)[j,s]))
    for n,oracle,base in [('F-N_Z','F-N_oracle','W200'),('H1_Z','H1_oracle','M2'),('H2','H2_oracle','M2')]:
        log = arrays['scale',n,'equal','overall.log_rmse'].mean(1)
        for metric in ['slow.rmse','slow_low.rmse','low.nrmse','overall.rmse']:
            a,b,c = [arrays['metrics',v,'equal',metric].mean(1) for v in (n,oracle,base)]
            tables['retention'].append(dict(model=n,metric=metric,retained=(c-a).mean()/(c-b).mean() if (c-b).mean()>1e-6 else np.nan,
                             corr=np.corrcoef(log,a-b)[0,1],**dict(zip(PEOPLE,a-b))))


@torch.no_grad()
def timing(run):
    p,s = 'P03',0
    raw = np.load(SRC/p/'timing.npy')
    tr,va = [dict(np.load(SRC/p/(part+'.npz'))) for part in ('train','validation')]
    meta = read_json(SRC/p/'meta.json')
    a = scales(tr,meta)
    def clock(fn,gpu_sync):
        times = []
        for i in range(120):
            if gpu_sync:
                torch.cuda.synchronize()
            start = perf_counter_ns()
            fn(i%100)
            if gpu_sync:
                torch.cuda.synchronize()
            times.append((perf_counter_ns()-start)/1000)
        return np.percentile(times[20:],[50,95])
    f,g = clock(lambda i:extract_amplitude_features(raw[i],np.arange(0,400,20),20),False)
    rows = []
    for n in CFG['development']+CFG['replay']:
        net,count = make(n,meta,a,s)
        file = 'slow.pt' if n.startswith('K') else 'equal.pt'
        net.load_state_dict(torch.load(run/n/p/'seed_0'/file,map_location='cpu',weights_only=True)['state_dict'])
        net.cuda().eval()
        x = tensor(n,va,meta)
        k = gpu(field(va,a))
        low,high = clock(lambda i:decode(net(x[i:i+1]),n,a,k[i:i+1] if n=='H1' else None),True)
        rows.append(dict(model=n,params=count,feature50=f,feature95=g,network50=low,network95=high))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('--probe',action='store_true')
    args = parser.parse_args()
    run = DEST/args.run
    setup('cuda')
    root = run/('H0' if args.probe else 'evaluation')
    root.mkdir()
    tables = evaluate(run,root,args.probe)
    if not args.probe and (run/'H0').exists():
        for key in ('metrics','local','calibration','scale'):
            with (run/'H0'/(key+'.csv')).open(encoding='utf-8-sig') as f:
                for r in csv.DictReader(f):
                    tables[key].append({k:v if k in ('subject','model','rule','group') else int(v) if k=='seed' else
                        float(v) if v!='NA' else np.nan for k,v in r.items() if v})
    arrays = aggregate(tables,PEOPLE,[0,1])
    if not args.probe:
        contrasts(tables,arrays)
        tables['timing'] = timing(run)
    store_tables(root,tables)
    atomic_json(root/'manifest.json',dict(time=stamp(),code=sha256(Path(__file__)),metrics=sha256(Path(__file__).with_name('stage4_metrics.py')),
                rows={k:len(v) for k,v in tables.items()}))


if __name__=='__main__':
    main()
