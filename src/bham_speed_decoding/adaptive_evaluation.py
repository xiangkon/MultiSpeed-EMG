"""Check the selected weights before testing and compare within participants."""
import csv
import json
from itertools import combinations
from pathlib import Path

from .adaptive_training import (OUT, ROOT, SPEEDS, AdaptiveGTCA, baseline, checkpoint, load,
                                restore, sha256, tasks, fit_path)
from .loss_evaluation import write_csv
from .analysis import signed_rank, holm
from src.k2muse_speed_decoding.training import scores
import numpy as np
import torch


def diagnostics(y, pred):
    y,pred = np.asarray(y,dtype=float),np.asarray(pred,dtype=float)
    slope = ((y-y.mean())*(pred-pred.mean())).mean()/y.var()
    bias = (pred-y).mean()
    residual = (pred-pred.mean())-slope*(y-y.mean())
    gain_mse = (slope-1)**2*y.var()
    residual_mse = np.mean(residual**2)
    np.testing.assert_allclose(gain_mse+bias**2+residual_mse, np.mean((pred-y)**2),atol=1e-12)
    return dict(slope=slope,gain_error=abs(slope-1),gain_mse=gain_mse,
                bias_mse=bias**2,residual_mse=residual_mse)


@torch.no_grad()
def infer(saved, spec, pool, speeds):
    q = saved['target_scale_rad_s']
    net = AdaptiveGTCA(saved['model'],spec,q,saved['amplitude_center'])
    net.load_state_dict(saved['state_dict'])
    net.cuda().eval()
    x = torch.as_tensor(np.concatenate([pool[v]['x'] for v in speeds]),device='cuda')
    z = (x-saved['mean'].cuda())/saved['scale'].cuda()
    out = net.components(z)
    components = torch.stack(out).cpu().numpy()
    if not np.isfinite(components).all():
        raise FloatingPointError('Invalid prediction')
    components[0] *= q
    if saved['model']=='gain':
        components[1] *= q
        components[3] *= q
        np.testing.assert_allclose(components[0],components[1]*components[2]+components[3],atol=1e-6)
    else:
        components[2] *= q
        np.testing.assert_allclose(components[0],components[1]*components[2],atol=1e-6)
    return dict(zip(speeds,np.split(components,np.cumsum([len(pool[v]['y']) for v in speeds])[:-1],axis=1)))


def audit(run,cfg,spec):
    current = None
    largest = 0.
    for key in tasks(cfg,spec):
        s,kind,c,k = key
        if s!=current:
            data,_ = load(s,cfg,('val',))
            current = s
        speeds = SPEEDS if c=='mixed' else (c,)
        saved = restore(fit_path(run,spec,key))
        if 'adaptive_reference' in spec and c=='mixed':
            previous = restore(checkpoint(OUT/spec['adaptive_reference'],key))
            if (previous['schedule_sha256']!=saved['schedule_sha256'] or
                    any(not torch.equal(previous[x],saved[x]) for x in ('mean','scale'))):
                raise ValueError(('Unpaired L4 fit',key))
        ref = restore(baseline(spec,s,c,k))
        hist = np.asarray(saved['history'])
        best = hist[hist[:,2].argmin()]
        if (tuple(saved[f] for f in ('subject','model','condition','seed'))!=key
                or saved['steps']!=cfg['updates'] or not np.isfinite(hist).all()
                or not np.array_equal(hist[:,0],np.arange(50,5001,50))
                or not np.allclose(hist[:,2],hist[:,3:].mean(axis=1))
                or best[0]!=saved['selected_step'] or best[2]!=saved['validation_mse']
                or saved['schedule_sha256']!=ref['schedule_sha256']
                or not torch.equal(saved['mean'],ref['mean']) or not torch.equal(saved['scale'],ref['scale'])):
            raise ValueError(key)
        pred = infer(saved,spec,data['val'],speeds)
        mse = np.array([np.mean((pred[v][0]-data['val'][v]['y'])**2) for v in speeds])
        np.testing.assert_allclose(mse,best[3:],rtol=1e-5,atol=1e-7)
        largest = max(largest,float(np.max(abs(mse-best[3:]))))
    print('Validation verified, max difference',largest,flush=True)


def collect(run,cfg,spec):
    rows = []
    for s in cfg['subjects']:
        data,_ = load(s,cfg,('test',))
        test = data['test']
        archive = {}
        p1 = OUT/spec['first_stage']/'fits'/s/'predictions.npz'
        p2 = OUT/spec['second_stage']/'fits'/s/'predictions.npz'
        with np.load(p1) as first, np.load(p2) as second:
            for v in SPEEDS:
                for field in ('time','y'):
                    np.testing.assert_array_equal(first[f'{v}_{field}'],test[v][field])
            for c in cfg['conditions']:
                for k in cfg['seeds']:
                    for name in ['gtca',*spec['models']]:
                        if name!='gtca':
                            saved = restore(fit_path(run,spec,(s,name,c,k)))
                            predictions = infer(saved,spec,test,SPEEDS)
                        for v in SPEEDS:
                            if name=='gtca':
                                pred = second[f"{spec['mixed_loss']}_{k}_{v}"] if c=='mixed' else first[f'gtca_{c}_{k}_{v}']
                            else:
                                outputs = predictions[v]
                                pred = outputs[0]
                                if c=='mixed' or 'adaptive_reference' not in spec:
                                    archive[f'{name}_{c}_{k}_{v}'] = outputs if name=='gain' else outputs[:3]
                            actual = test[v]['y']
                            rows.append(dict(subject=s,model=name,condition=c,seed=k,speed=v,
                                             **scores(actual,pred),**diagnostics(actual,pred)))
        path = run/'fits'/s/'predictions.npz'
        if not path.exists():
            np.savez_compressed(path,**archive)
        with np.load(path) as f:
            for key,values in archive.items():
                np.testing.assert_array_equal(f[key],values)
    return rows


def report(rows,cfg,spec):
    models = ['gtca',*spec['models']]
    lookup = {(r['subject'],r['model'],r['condition'],r['seed'],r['speed']):r for r in rows}
    n = len(cfg['subjects'])
    if len(lookup)!=len(rows) or len(rows)!=n*len(models)*3*len(cfg['seeds'])*2:
        raise ValueError('Incomplete test matrix')
    draws = np.random.default_rng(cfg['statistics_seed']).integers(n,size=(cfg['bootstrap'],n))
    def vector(m,c,v,metric='rmse'):
        return np.array([np.mean([float(lookup[s,m,c,k,v][metric]) for k in cfg['seeds']])
                         for s in cfg['subjects']])
    def boot(x):
        return x[draws].mean(1)
    changes, comparisons = [],[]
    for v in SPEEDS:
        effects = {}
        for m in models:
            a,b = vector(m,v,v),vector(m,'mixed',v)
            effects[m] = dict(mixed=b,increment=b-a,gain_error=vector(m,'mixed',v,'gain_error'))
            pct = (b.mean()/a.mean()-1)*100
            lo,hi = np.percentile((boot(b)/boot(a)-1)*100,[2.5,97.5])
            changes.append(dict(model=m,speed=v,single=a.mean(),mixed=b.mean(),delta=(b-a).mean(),
                                pct=pct,ci_low=lo,ci_high=hi,n_increased=int((b>a).sum()),
                                **{metric:vector(m,'mixed',v,metric).mean() for metric in
                                   ('nrmse','r2','r','slope','gain_error','gain_mse','bias_mse','residual_mse')}))
        for field in ('mixed','increment','gain_error'):
            for left,right in combinations(models,2):
                d = effects[right][field]-effects[left][field]
                lo,hi = np.percentile(boot(d),[2.5,97.5])
                comparisons.append(dict(speed=v,field=field,model=right,reference=left,diff=d.mean(),
                                        lo=lo,hi=hi,n_lower=int((d<0).sum()),p=signed_rank(d)))
    for field in ('mixed','increment','gain_error'):
        family = [r for r in comparisons if r['field']==field]
        for row,p in zip(family,holm([r['p'] for r in family])):
            row['holm_6'] = p
    return changes,comparisons


def compare_losses(rows,cfg,spec):
    """Pair MSE and L4 within model, speed, subject and seed before subject inference."""
    with (OUT/spec['adaptive_reference']/'metrics.csv').open(newline='') as stream:
        old = list(csv.DictReader(stream))
    def index(records):
        return {(r['subject'],r['model'],r['condition'],int(r['seed']),r['speed']):r for r in records}
    a,b = index(old),index(rows)
    if a.keys()!=b.keys() or len(old)!=len(rows):
        raise ValueError('Incomplete L4 comparison')
    for key,r in a.items():
        if int(r['windows'])!=b[key]['windows']:
            raise ValueError(key)
        if key[2]!='mixed':
            np.testing.assert_allclose(float(r['rmse']),b[key]['rmse'],rtol=1e-6,atol=1e-8)
    n = len(cfg['subjects'])
    draws = np.random.default_rng(cfg['statistics_seed']).integers(n,size=(cfg['bootstrap'],n))
    result = []
    for m in spec['models']:
        for v in SPEEDS:
            def values(table):
                return np.array([np.mean([float(table[s,m,'mixed',k,v]['rmse']) for k in cfg['seeds']])
                                 for s in cfg['subjects']])
            l4,mse = values(a),values(b)
            delta = mse-l4
            lo,hi = np.percentile(delta[draws].mean(1),[2.5,97.5])
            result.append(dict(model=m,speed=v,l4=l4.mean(),mse=mse.mean(),diff=delta.mean(),
                               lo=lo,hi=hi,n_lower=int((delta<0).sum()),p=signed_rank(delta)))
    for row,p in zip(result,holm([r['p'] for r in result])):
        row['holm_4'] = p
    return result


def evaluate(run):
    torch.set_num_threads(1)
    manifest = json.loads((run/'manifest.json').read_text())
    cfg,spec = manifest['config'],manifest['spec']
    for p,digest in manifest['sha256'].items():
        if sha256(ROOT/p)!=digest:
            raise ValueError(p)
    audit(run,cfg,spec)
    rows = collect(run,cfg,spec)
    changes,comparisons = report(rows,cfg,spec)
    if 'adaptive_reference' in spec:
        write_csv(run/'loss_comparison.csv',compare_losses(rows,cfg,spec))
    for name,values in [('metrics',rows),('summary',changes),('paired',comparisons)]:
        write_csv(run/(name+'.csv'),values)
    print(len(rows),'measurements',flush=True)
    for row in changes:
        print(row['model'],row['speed'],row['mixed'],row['pct'])


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    evaluate(parser.parse_args().run.resolve())
