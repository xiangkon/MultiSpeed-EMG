"""Evaluate the same architecture and windows in both single- and mixed-speed runs."""
import csv
from pathlib import Path
import numpy as np
import torch
from src.gtca_l11_study import ROOT,DATASETS,u,context,pool
from src.gtca_shared_evaluation import write_csv,scores
from src.k2muse_speed_decoding.training import predict,scaler
from src.bham_speed_decoding.analysis import signed_rank,holm


def summarize(rows,cfg,speeds,name):
    n = len(cfg['subjects'])
    index = {(r['subject'],r['seed'],r['speed']):r for r in rows}
    if len(index)!=len(rows) or len(index)!=n*len(speeds)*len(cfg['seeds']):
        raise ValueError('Incomplete pairs')
    def matrix(field):
        return np.array([[[index[s,k,v][field] for v in speeds] for k in cfg['seeds']]
                         for s in cfg['subjects']]).mean(1)
    a,z = matrix('single'),matrix('mixed')
    draw = np.random.default_rng(20261221).integers(n,size=(10000,n))
    result = []
    for j,v in enumerate([*speeds,'overall']):
        x,y = (a.mean(1),z.mean(1)) if v=='overall' else (a[:,j],z[:,j])
        lo,hi = np.percentile(100*(y[draw].mean(1)/x[draw].mean(1)-1),[2.5,97.5])
        result.append(dict(dataset=name,speed=v,single=x.mean(),mixed=y.mean(),diff=(y-x).mean(),
                           pct=100*(y.mean()/x.mean()-1),low=lo,high=hi,n_up=int((y>x).sum()),p=signed_rank(y-x)))
    return result


def evaluate(run,factory):
    torch.set_num_threads(1)
    record = u.read_json(run/'manifest.json')
    for f,h in record['hashes'].items():
        if u.sha256(ROOT/f)!=h:
            raise ValueError(f)
    with (ROOT/record['mixed']/'metrics.csv').open(encoding='utf-8-sig',newline='') as f:
        mixed = {(r['dataset'],r['subject'],int(r['seed']),r['speed']):r for r in csv.DictReader(f)
                 if r['model']=='pyramid'}
    if len(mixed)!=400:
        raise ValueError('Incomplete mixed results')
    rows,summary,hashes = [],[],{}
    largest = 0.
    for name in DATASETS:
        torch.use_deterministic_algorithms(name=='ultra')
        _,old,cfg,speeds = context(name)
        cfg = dict(cfg,target_scale_rad_s=1.)
        assert cfg==record['configs'][name]
        pairs = []
        for part in ['val','test']:
            for s in cfg['subjects']:
                data = pool(name,old,cfg,s,['train','val'] if part=='val' else ['test'])
                for v in speeds:
                    for k in cfg['seeds']:
                        key = f'{name}/fits/{s}/{v}_{k}.pt'
                        saved = torch.load(run/key,weights_only=True,map_location='cpu')
                        if part=='val':
                            hashes[key] = u.sha256(run/key)
                            hist = np.array(saved['history'])
                            best = hist[hist[:,2].argmin()]
                            if (saved['subject']!=s or saved['model']!='pyramid' or saved['condition']!=v
                                or saved['seed']!=k or saved['steps']!=5000 or saved['target_scale_rad_s']!=1.
                                or saved['loss']!='MSE' or not np.isfinite(hist).all()
                                or not np.array_equal(hist[:,0],np.arange(50,5001,50))
                                or best[0]!=saved['selected_step'] or best[2]!=saved['validation_mse']):
                                raise ValueError(key)
                            for fld,arr in zip(['mean','scale'],scaler(data['train'],[v],'x')):
                                np.testing.assert_array_equal(saved[fld].numpy(),arr)
                        elif hashes[key]!=u.sha256(run/key):
                            raise ValueError(key)
                        pred = predict(saved,data[part],speed_order=[v],factory=factory)[v]
                        stats = scores(data[part][v]['y'],pred)
                        if part=='val':
                            mse = stats['rmse']**2
                            np.testing.assert_allclose(mse,best[2],rtol=1e-5,atol=1e-7)
                            largest = max(largest,abs(mse-best[2]))
                        else:
                            r = mixed[name,s,k,v]
                            assert int(r['windows'])==stats['windows']
                            np.testing.assert_allclose(float(r['rmse'])/float(r['nrmse']),
                                                       stats['rmse']/stats['nrmse'],rtol=1e-9)
                            pairs.append(dict(dataset=name,subject=s,speed=v,seed=k,windows=stats['windows'],
                                              single=stats['rmse'],mixed=float(r['rmse'])))
        rows.extend(pairs)
        summary.extend(summarize(pairs,cfg,speeds,name))
    for family in [*DATASETS,'overall']:
        sub = [r for r in summary if ('overall' if r['speed']=='overall' else r['dataset'])==family]
        for r,p in zip(sub,holm([r['p'] for r in sub])):
            r['holm'] = p
            print(r['dataset'],r['speed'],*[round(float(x),7) for x in list(r.values())[2:]])
    write_csv(run/'metrics.csv',rows)
    write_csv(run/'summary.csv',summary)
    u.write_json(run/'evaluation.json',dict(hashes=hashes,max_validation_difference=largest,
                 evaluator=u.sha256(Path(__file__)),summary=u.sha256(run/'summary.csv'),metrics=u.sha256(run/'metrics.csv')))
    print(len(rows),largest)
