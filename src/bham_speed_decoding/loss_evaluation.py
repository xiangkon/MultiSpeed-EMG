"""Validation-only hyperparameter choice and paired BHaM GTCA evaluation."""
import csv
import json

from .losses import OUT, SPEEDS, checkpoint, load, model, restore, target, variants
from .analysis import signed_rank, holm
from src.k2muse_speed_decoding.training import predict, scores
import numpy as np
import torch


def write_csv(path, rows):
    with path.open('x',newline='',encoding='utf-8') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select(run, ref, cfg, spec):
    """Verify every candidate checkpoint before looking at any test prediction."""
    records = []
    pool = list(variants(spec))
    for subject in cfg['subjects']:
        data,_ = load(subject,cfg)
        for seed in cfg['seeds']:
            base = restore(checkpoint(ref,(subject,'gtca','mixed',seed)))
            for code,w in pool:
                saved = base if code=='L2' else restore(target(run,subject,code,w,seed))
                hist = np.asarray(saved['history'])
                best = hist[hist[:,2].argmin()]
                if (saved['subject']!=subject or saved['seed']!=seed or saved['steps']!=cfg['updates']
                        or saved['loss']!=('interval_mean' if code=='L2' else code)
                        or saved.get('weight',0.)!=w or saved['condition']!='mixed'
                        or not np.array_equal(hist[:,0], np.arange(50,5001,50))
                        or not np.isfinite(hist).all() or best[0]!=saved['selected_step']
                        or best[2]!=saved['validation_mse'] or not np.allclose(hist[:,2],hist[:,3:].mean(1))
                        or saved['schedule_sha256']!=base['schedule_sha256']
                        or not torch.equal(base['mean'],saved['mean'])
                        or not torch.equal(base['scale'],saved['scale'])):
                    raise ValueError((subject,seed,code,w))
                pred = predict(saved,data['val'],speed_order=SPEEDS,factory=model)
                mse = [np.mean((pred[v]-data['val'][v]['y'])**2) for v in SPEEDS]
                np.testing.assert_allclose(mse,best[3:],rtol=1e-5,atol=1e-7)
                records.append(dict(code=code,weight=w,subject=subject,seed=seed,score=float(best[2])))
    validation = {pair:float(np.mean([r['score'] for r in records if (r['code'],r['weight'])==pair]))
                  for pair in pool}
    choices = {code:min((w for c,w in pool if c==code),key=lambda w:validation[code,w])
               for code in spec['losses']}
    return choices, [dict(code=c,weight=w,validation_mse=score,selected=w==choices[c])
                     for (c,w),score in validation.items()]


def collect(run,ref,cfg,choices):
    rows = []
    for s in cfg['subjects']:
        data,_ = load(s,cfg,('test',))
        test = data['test']
        new = {}
        with np.load(ref/'fits'/s/'predictions.npz') as old:
            for v in SPEEDS:
                for k in ('time','y'):
                    np.testing.assert_array_equal(test[v][k],old[f'{v}_{k}'])
            for seed in cfg['seeds']:
                for code,w in [('single',0.),*choices.items()]:
                    if code=='single':
                        pred = {v:old[f'gtca_{v}_{seed}_{v}'] for v in SPEEDS}
                    elif code=='L2':
                        pred = {v:old[f'gtca_mixed_{seed}_{v}'] for v in SPEEDS}
                    else:
                        saved = restore(target(run,s,code,w,seed))
                        pred = predict(saved,test,speed_order=SPEEDS,factory=model)
                        new.update({f'{code}_{seed}_{v}':pred[v] for v in SPEEDS})
                    for v in SPEEDS:
                        rows.append(dict(subject=s,seed=seed,loss=code,weight=w,speed=v,
                                         **scores(test[v]['y'],pred[v])))
        np.savez_compressed(run/'fits'/s/'predictions.npz',**new)
    return rows


def summarize(rows,cfg,codes):
    index = {(r['subject'],r['seed'],r['loss'],r['speed']):float(r['rmse']) for r in rows}
    n = len(cfg['subjects'])
    if len(index)!=len(rows) or len(rows)!=n*len(cfg['seeds'])*(1+len(codes))*2:
        raise ValueError('Incomplete or duplicated evaluation rows')
    draws = np.random.default_rng(cfg['statistics_seed']).integers(n,size=(cfg['bootstrap'],n))
    def vector(code,v):
        return np.array([np.mean([index[s,k,code,v] for k in cfg['seeds']]) for s in cfg['subjects']])
    def boot_mean(x):
        return x[draws].mean(1)
    results = []
    for code in codes:
        for v in SPEEDS:
            a,b = vector('single',v),vector(code,v)
            delta = b-a
            gain = (b.mean()/a.mean()-1)*100
            lo,hi = np.percentile((boot_mean(b)/boot_mean(a)-1)*100,[2.5,97.5])
            results.append(dict(loss=code,speed=v,single=a.mean(),mixed=b.mean(),delta=delta.mean(),
                                increase_pct=gain,ci_low=lo,ci_high=hi,
                                n_increased=int((delta>0).sum()),p=signed_rank(delta)))
    for row,p in zip(results,holm([r['p'] for r in results])):
        row['holm_12'] = p
    return results


def evaluate(run):
    record = json.loads((run/'manifest.json').read_text())
    cfg,spec = record['config'],record['spec']
    ref = OUT/spec['reference']
    choices,validation = select(run,ref,cfg,spec)
    print('Validation',validation,flush=True)
    path = run/'validation.csv'
    if not path.exists():
        write_csv(path,validation)
    rows = collect(run,ref,cfg,choices)
    summary = summarize(rows,cfg,choices)
    write_csv(run/'metrics.csv',rows)
    write_csv(run/'summary.csv',summary)
    print('Verified',len(rows),'rows')
    for r in summary:
        print(r['loss'],r['speed'],f"{r['mixed']:.5f} {r['increase_pct']:+.3f}%")
