"""Audit the GTCA ablation and pair each speed with its 15k single fit."""
import csv
from pathlib import Path
import numpy as np
import torch
from src.gtca_mse_15k import BASE,ROOT,SPEC,u,protocol,inputs,model,scaler,sampling
from src.gtca_15k_evaluation import predict,check_fit,scores,write_csv
from src.pyramid_evaluation import summarize


def evaluate(run):
    assert u.sha256(BASE/'metrics.csv')==u.read_json(BASE/'evaluation.json')['outputs']['metrics']
    with (BASE/'metrics.csv').open(encoding='utf-8-sig',newline='') as f:
        base = {(r['dataset'],r['subject'],int(r['seed']),r['speed'],r['condition']):r
                for r in csv.DictReader(f) if r['model']=='gtca' and r['condition'] in ('mixed',r['speed'])}
    assert len(base)==800
    net = model('gtca').cuda().eval()
    hashes,rows,summary = {},[],[]
    for name in SPEC['mixed_runs']:
        _,old,cfg,speeds = protocol(name)
        torch.use_deterministic_algorithms(name=='ultra')
        for split in ('val','test'):
            for s in cfg['subjects']:
                data = inputs(name,old,cfg,s,['train','val'] if split=='val' else ['test'])
                if split=='val':
                    stats = scaler(data['train'],speeds,'x')
                for k in cfg['seeds']:
                    key = f'{name}/fits/{s}/MSE_{k}.pt'
                    saved = torch.load(run/key,map_location='cpu',weights_only=True)
                    if split=='val':
                        hashes[key] = u.sha256(run/key)
                        best = check_fit(saved,(s,'gtca','mixed',k),sampling(data,speeds,cfg,k)[1],stats,mixed_mse=True)
                    else:
                        assert hashes[key]==u.sha256(run/key)
                        best = min(saved['history'],key=lambda r:r[2])
                    pred = predict(net,saved,best[0],data[split],speeds,'gtca')
                    for j,v in enumerate(speeds):
                        metrics = scores(data[split][v]['y'],pred[j])
                        if split=='val':
                            np.testing.assert_allclose(metrics['rmse']**2,best[3+j],rtol=1e-5,atol=1e-7)
                            continue
                        single = base[name,s,k,v,v]
                        mixed = base[name,s,k,v,'mixed']
                        assert int(single['windows'])==int(mixed['windows'])==metrics['windows']
                        for code,z in [('MSE',metrics['rmse']),('L11',float(mixed['rmse']))]:
                            rows.append(dict(dataset=name,subject=s,seed=k,speed=v,loss=code,
                                             single=float(single['rmse']),mixed=z,windows=metrics['windows']))
        for code in ('MSE','L11'):
            subset = [r for r in rows if r['dataset']==name and r['loss']==code]
            for r in summarize(subset,cfg,speeds,name):
                print(name,code,r['speed'],r['single'],r['mixed'],r['pct'],flush=True)
                summary.append(dict(loss=code,**r))
    assert len(hashes)==170 and len(rows)==800 and len(summary)==14
    write_csv(run/'metrics.csv',rows)
    write_csv(run/'summary.csv',summary)
    u.write_json(run/'evaluation.json',dict(hashes=hashes,evaluator=u.sha256(Path(__file__)),
                 metrics=u.sha256(run/'metrics.csv'),summary=u.sha256(run/'summary.csv')))
