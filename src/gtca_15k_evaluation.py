"""Replay 15k validation minima before testing. Subject is the statistical unit."""
from pathlib import Path
import csv
import numpy as np
import torch
from src.gtca_15k import ROOT, SPEC, MODELS, model, inputs, sampling, location, protocol, scaler, u
from src.bham_speed_decoding.analysis import signed_rank,holm
from src.bham_speed_decoding.loss_evaluation import write_csv
from src.k2muse_speed_decoding.training import scores


def check_fit(saved,key,plan,stats,*,mixed_mse=False):
    s,m,c,k = key
    hist = np.array(saved['history'])
    best = hist[hist[:,2].argmin()]
    shared = m=='gtca' and c=='mixed' and not mixed_mse
    if (saved['subject']!=s or saved['seed']!=k or saved['schedule_sha256']!=plan or
            saved['loss']!=('L11' if shared else 'MSE') or not np.isfinite(hist).all() or
            not np.array_equal(hist[:,0],np.arange(50,15001,50))):
        raise ValueError(key)
    np.testing.assert_allclose(hist[:,2],hist[:,3:].mean(1))
    state = saved['states'][int(best[0])]
    if m!='mlp' and state['target_scale'].item()!=1:
        raise ValueError('Scaled output')
    if not shared:
        assert (saved['model'],saved['condition'])==(m,c)
        for f,expected in zip(('mean','scale'),stats):
            np.testing.assert_array_equal(saved[f].numpy(),expected)
    return best


@torch.no_grad()
def predict(net,saved,step,part,speeds,m):
    net.load_state_dict(saved['states'][int(step)])
    field = 'features' if m=='mlp' else 'x'
    x = torch.as_tensor(np.concatenate([part[v][field] for v in speeds]),device='cuda',dtype=torch.float32)
    if saved['loss']=='MSE':
        x = (x-saved['mean'].cuda())/saved['scale'].cuda()
    chunks = [x] if m=='mlp' or len(speeds)==2 else x.split(256)
    pred = torch.cat([net(z).flatten() for z in chunks]).cpu().numpy()
    return np.split(pred,np.cumsum([len(part[v]['y']) for v in speeds])[:-1])


def collect(run,name,ds,split,hashes,people=None):
    torch.use_deterministic_algorithms(name=='ultra')
    _,old,cfg,speeds = ds
    valid = split=='val'
    nets = {m:model(m).cuda().eval() for m in MODELS}
    src = ROOT/SPEC['mixed_runs'][name]
    verified = u.read_json(src/'evaluation.json')
    rows,largest = [],0.
    if not valid:
        assert u.sha256(src/'metrics.csv')==verified['outputs']['metrics']
        with (src/'metrics.csv').open(encoding='utf-8-sig',newline='') as f:
            archive = {(r['subject'],int(r['seed']),r['speed']):r for r in csv.DictReader(f)
                       if (name=='bham' or r['loss']=='L11') and int(r['limit'])==15000}
        assert len(archive)==len(cfg['subjects'])*len(cfg['seeds'])*len(speeds)
    for s in people or cfg['subjects']:
        data = inputs(name,old,cfg,s,['train','val'] if valid else ['test'])
        for c in [*speeds,'mixed']:
            group = speeds if c=='mixed' else (c,)
            tested = group if valid else speeds
            if valid:
                plans = {k:sampling(data,group,cfg,k)[1] for k in cfg['seeds']}
            for m,net in nets.items():
                if valid:
                    stats = scaler(data['train'],group,'features' if m=='mlp' else 'x')
                for k in cfg['seeds']:
                    path = location(run,name,s,m,c,k)
                    f = path.relative_to(ROOT).as_posix()
                    saved = torch.load(path,weights_only=True,map_location='cpu')
                    if valid:
                        hashes[f] = u.sha256(path)
                        if m=='gtca' and c=='mixed' and hashes[f]!=verified['hashes'][path.relative_to(src).as_posix()]:
                            raise ValueError(path)
                        best = check_fit(saved,(s,m,c,k),plans[k],stats)
                    else:
                        if u.sha256(path)!=hashes[f]:
                            raise ValueError(path)
                        best = min(saved['history'],key=lambda r:r[2])
                    pred = predict(net,saved,best[0],data[split],tested,m)
                    for j,v in enumerate(tested):
                        metrics = scores(data[split][v]['y'],pred[j])
                        if valid:
                            mse = metrics['rmse']**2
                            np.testing.assert_allclose(mse,best[3+j],rtol=1e-5,atol=1e-7,err_msg=f)
                            largest = max(largest,abs(mse-best[3+j]))
                        else:
                            if m=='gtca' and c=='mixed':
                                np.testing.assert_allclose(metrics['rmse'],float(archive[s,k,v]['rmse']),rtol=1e-6)
                            rows.append(dict(dataset=name,subject=s,condition=c,speed=v,model=m,seed=k,
                                             step=int(best[0]),**metrics))
    print(name,split,len(rows),'max validation discrepancy',largest,flush=True)
    return rows,largest


def summarize(name,rows,cfg,speeds):
    index = {(r['subject'],r['model'],r['condition'],r['seed'],r['speed']):r for r in rows}
    n = len(cfg['subjects'])
    assert len(index)==len(rows)==n*len(MODELS)*(len(speeds)+1)*len(cfg['seeds'])*len(speeds)
    draws = np.random.default_rng(20261221).integers(n,size=(10000,n))
    summary,tests,within = [],[],[]
    def vector(m,c,v):
        return np.array([np.mean([index[s,m,c,k,v]['rmse'] for k in cfg['seeds']]) for s in cfg['subjects']])
    for label in [*speeds,'overall']:
        cols = speeds if label=='overall' else [label]
        values = {}
        for m in MODELS:
            a = np.mean([vector(m,v,v) for v in cols],axis=0)
            z = np.mean([vector(m,'mixed',v) for v in cols],axis=0)
            if np.any(a<=0):
                raise ValueError('Nonpositive single-speed RMSE')
            delta = z-a
            pct = 100*(z.mean()/a.mean()-1)
            lo,hi = np.percentile(100*(z[draws].mean(1)/a[draws].mean(1)-1),[2.5,97.5])
            summary.append(dict(dataset=name,speed=label,model=m,single=a.mean(),mixed=z.mean(),
                                diff=delta.mean(),pct=pct,low=lo,high=hi,n_up=int((delta>0).sum())))
            within.append(dict(dataset=name,speed=label,model=m,diff=delta.mean(),p=signed_rank(delta)))
            values[m] = dict(single=a,mixed=z,increment=delta,individual_pct=100*delta/a)
        for m in MODELS[1:]:
            for metric,ref in values['gtca'].items():
                other = values[m][metric]
                d = other-ref
                lo,hi = np.percentile(d[draws].mean(1),[2.5,97.5])
                tests.append(dict(dataset=name,speed=label,metric=metric,baseline=m,n=n,
                                  n_better=int((d>0).sum()),diff=d.mean(),low=lo,high=hi,p=signed_rank(d)))
    return summary,tests,within


def correct(tests,within):
    for overall in (False,True):
        for metric in ('single','mixed','increment','individual_pct','within'):
            source = within if metric=='within' else tests
            family = [r for r in source if r.get('metric','within')==metric and (r['speed']=='overall')==overall]
            assert len(family)==(2 if overall else 5)*(4 if metric=='within' else 3)
            for row,p in zip(family,holm([r['p'] for r in family])):
                row['holm'] = p


def evaluate(run):
    torch.set_num_threads(1)
    record = u.read_json(run/'manifest.json')
    if record['spec']!=SPEC or any(u.sha256(ROOT/f)!=h for f,h in record['hashes'].items()):
        raise ValueError('Changed inputs')
    datasets = {name:protocol(name) for name in SPEC['mixed_runs']}
    hashes,errors = {},{}
    for name,ds in datasets.items():
        assert record['configs'][name]==ds[2]
        _,errors[name] = collect(run,name,ds,'val',hashes)
    assert len(hashes)==2280
    rows,summary,tests,within = [],[],[],[]
    for name,ds in datasets.items():
        part,_ = collect(run,name,ds,'test',hashes)
        rows.extend(part)
        a,t,w = summarize(name,part,ds[2],ds[3])
        summary.extend(a)
        tests.extend(t)
        within.extend(w)
    correct(tests,within)
    outputs = {}
    for key,data in [('metrics',rows),('summary',summary),('paired',tests),('within',within)]:
        path = run/f'{key}.csv'
        write_csv(path,data)
        outputs[key] = u.sha256(path)
    u.write_json(run/'evaluation.json',dict(hashes=hashes,max_validation_error=errors,outputs=outputs,
                                             evaluation_code=u.sha256(Path(__file__))))
    print('Completed',len(hashes),'fits',len(rows),'tests',flush=True)
