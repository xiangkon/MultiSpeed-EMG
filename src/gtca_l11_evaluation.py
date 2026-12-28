"""Validation-only selection followed by subject-paired tests for all L11 networks."""
import csv
from pathlib import Path
import numpy as np
import torch
from src.gtca_l11_study import (DATASETS, DESIGN, KINDS, TRAINED, FIXED, PRIOR, ROOT, context, factory, paired_inputs,
                                pool, u)
from src.gtca_shared_evaluation import predict, scores, write_csv
from src.bham_speed_decoding.analysis import signed_rank, holm
from src.ultra_speed_decoding.gtca_interval_baselines import _load, bootstrap_interval, BOOTSTRAP


def baselines(name,ref):
    if name=='ultra':
        return _load(ref.parent.parent)
    models = {m:{} for m in ('CNN-LSTM','CNN','MLP')}
    with (ref/'metrics.csv').open(encoding='utf-8-sig',newline='') as stream:
        for r in csv.DictReader(stream):
            if r['model']=='gtca' or r['condition']!='mixed':
                continue
            key = r['subject'],'mixed',r['seed'],r['speed']
            rows = models[r['model'].upper().replace('_','-')]
            if key in rows:
                raise ValueError(key)
            rows[key] = r
    return models


def audit(saved,key,plan):
    digest,mean,scale = plan
    history = np.asarray(saved['history'])
    best = history[history[:,2].argmin()]
    state = saved['state_dict']
    if (tuple(saved[k] for k in ('subject','kind','seed'))!=key or saved['loss']!='L11'
        or saved['steps']!=5000 or saved['schedule_sha256']!=digest
        or saved['output_factor']!=1. or state['target_scale'].item()!=1.
        or not np.isfinite(history).all() or not np.array_equal(history[:,0],np.arange(50,5001,50))
        or best[0]!=saved['selected_step'] or best[2]!=saved['validation_mse']):
        raise ValueError(key)
    np.testing.assert_allclose(history[:,2],history[:,3:].mean(1))
    np.testing.assert_array_equal(state['emg_mean'].numpy().ravel(),mean)
    np.testing.assert_array_equal(state['emg_scale'].numpy().ravel(),scale)
    return best[3:]


def collect(run,name,split,hashes):
    torch.use_deterministic_algorithms(name=='ultra')
    ref,old,cfg,speeds = context(name)
    cfg = dict(cfg,target_scale_rad_s=1.)
    valid = split=='val'
    controls = {} if valid else baselines(name,ref)
    nets = {m:factory(m)(target_scale=1.).cuda().eval() for m in TRAINED}
    if not valid:
        archive = PRIOR/name/'metrics.csv'
        if u.sha256(archive)!=u.read_json(PRIOR/name/'evaluation.json')['outputs']['metrics.csv']:
            raise ValueError(archive)
        with archive.open(encoding='utf-8-sig',newline='') as stream:
            controls['gtca_q'] = {(r['subject'],'mixed',r['seed'],r['speed']):r for r in csv.DictReader(stream)
                                  if r['loss']=='L11'}
    rows,largest = [],0.
    for s in cfg['subjects']:
        data = pool(name,old,cfg,s,['train','val'] if valid else ['test'])
        part = data[split]
        for k in cfg['seeds']:
            if valid:
                plan = paired_inputs(name,ref,s,k,data['train'],speeds,cfg)[1:]
            for m,net in nets.items():
                path = run/name/'fits'/s/f'{m}_{k}.pt'
                rel = path.relative_to(run).as_posix()
                saved = torch.load(path,weights_only=True,map_location='cpu')
                if valid:
                    hashes[rel] = u.sha256(path)
                    expected = audit(saved,(s,m,k),plan)
                elif hashes[rel]!=u.sha256(path):
                    raise ValueError(path)
                pred = predict(net,saved['state_dict'],part,speeds,1.,name)
                for j,v in enumerate(speeds):
                    stats = scores(part[v]['y'],pred[v])
                    if valid:
                        mse = stats['rmse']**2
                        np.testing.assert_allclose(mse,expected[j],rtol=1e-5,atol=1e-7)
                        largest = max(largest,abs(mse-expected[j]))
                    rows.append(dict(dataset=name,subject=s,seed=k,model=m,speed=v,**stats))
            for model,archive in controls.items():
                for v in speeds:
                    r = archive[s,'mixed',str(k),v]
                    y = part[v]['y']
                    if int(r.get('sample_count',r.get('windows')))!=len(y):
                        raise ValueError((model,s,k,v))
                    np.testing.assert_allclose(float(r['rmse'])/float(r['nrmse']),np.sqrt(np.mean(y**2)),rtol=1e-8)
                    rows.append(dict(dataset=name,subject=s,seed=k,model=model,speed=v,
                                     **{f:float(r[f]) for f in ('rmse','nrmse','r2')},r='',error_std='',windows=len(y)))
    index = {(r['model'],r['subject'],r['seed'],r['speed']):r['rmse'] for r in rows}
    values = {m:np.array([[[index[m,s,k,v] for v in speeds] for k in cfg['seeds']]
                          for s in cfg['subjects']]).mean(1) for m in [*TRAINED,*controls]}
    if len(index)!=len(rows) or not all(np.isfinite(z).all() for z in values.values()):
        raise ValueError('Duplicate or invalid errors')
    print(name,split,len(rows),'max validation discrepancy',largest,flush=True)
    return rows,values,speeds,largest


def summarize(name,values,speeds):
    summary,tests = [],[]
    for j,v in enumerate([*speeds,'overall']):
        metric = {m:(x.mean(1) if v=='overall' else x[:,j]) for m,x in values.items()}
        for m,x in metric.items():
            summary.append(dict(dataset=name,model=m,speed=v,rmse=float(x.mean())))
        for m in KINDS:
            for control in ['gtca','CNN-LSTM','CNN','MLP']:
                if m==control:
                    continue
                d = metric[control]-metric[m]
                low,high = bootstrap_interval(d,BOOTSTRAP)
                tests.append(dict(dataset=name,model=m,control=control,speed=v,n=len(d),
                                  improved=int((d>0).sum()),diff=d.mean(),low=low,high=high,p=signed_rank(d)))
    return summary,tests


def adjust(rows):
    for overall in [True,False]:
        part = [r for r in rows if (r['speed']=='overall')==overall]
        def correct(items,key,count):
            if len(items)!=count:
                raise ValueError((key,len(items)))
            for row,p in zip(items,holm([r['p'] for r in items])):
                row[key] = p
        direct = [r for r in part if r['control']=='gtca']
        correct(direct,'holm',10 if overall else 25)
        external = [r for r in part if r['control']!='gtca']
        for m in KINDS:
            correct([r for r in external if r['model']==m],'holm',6 if overall else 15)
        correct([r for r in external if r['model']!='gtca'],'holm_all_variants',30 if overall else 75)
    for row in rows:
        row.setdefault('holm_all_variants','')


def scale_tests(name,values,speeds):
    rows = []
    for m,control in [(FIXED,'gtca_q'),('gtca','gtca_q'),('gtca',FIXED)]:
        for j,v in enumerate([*speeds,'overall']):
            def column(key):
                return values[key].mean(1) if v=='overall' else values[key][:,j]
            new,old = column(m),column(control)
            d = new-old
            lo,hi = bootstrap_interval(d,BOOTSTRAP)
            rows.append(dict(dataset=name,model=m,control=control,speed=v,old=old.mean(),new=new.mean(),
                             pct=100*(new.mean()/old.mean()-1),diff=d.mean(),low=lo,high=hi,
                             n_improved=int((d<0).sum()),p=signed_rank(d)))
    return rows


def evaluate(run):
    torch.set_num_threads(1)
    record = u.read_json(run/'manifest.json')
    if record['spec']!=DESIGN or (run/'evaluation.json').exists():
        raise ValueError('Different or completed study')
    for path,digest in record['sha256'].items():
        if u.sha256(ROOT/path)!=digest:
            raise ValueError(path)
    hashes,ratios,checks = {},{},{}
    for name in DATASETS:
        _,values,speeds,checks[name] = collect(run,name,'val',hashes)
        ratios[name] = {m:(x.mean(0)/values['gtca'].mean(0)).tolist() for m,x in values.items()}
    scores_by_kind = {m:float(np.mean([np.mean(ratios[n][m]) for n in DATASETS])) for m in KINDS}
    selected = min(DESIGN['variants'],key=scores_by_kind.get)
    selection = dict(validation_ratios=ratios,score=scores_by_kind,selected=selected,
                     max_validation_difference=checks,checkpoints=hashes)
    lock = run/'selection.json'
    if lock.exists():
        if u.read_json(lock)!=selection:
            raise ValueError('Selection changed')
    else:
        u.write_json(lock,selection)
    print('Locked',selected,scores_by_kind,flush=True)
    metrics,summary,tests,scale = [],[],[],[]
    for name in DATASETS:
        rows,values,speeds,_ = collect(run,name,'test',hashes)
        metrics.extend(rows)
        scale.extend(scale_tests(name,values,speeds))
        means,pairs = summarize(name,values,speeds)
        summary.extend(means)
        tests.extend(pairs)
    adjust(tests)
    for overall in (True,False):
        part = [r for r in scale if (r['speed']=='overall')==overall]
        for row,p in zip(part,holm([r['p'] for r in part])):
            row['holm'] = p
    outputs = {}
    for key,values in [('metrics',metrics),('summary',summary),('paired',tests),('scale',scale)]:
        path = run/f'{key}.csv'
        write_csv(path,values)
        outputs[path.name] = u.sha256(path)
    u.write_json(run/'evaluation.json',dict(outputs=outputs,selection=u.sha256(lock),
                evaluation_code=u.sha256(Path(__file__))))
    for m in KINDS:
        wins = [r for r in tests if r['model']==m and r['speed']!='overall' and r['diff']>0 and r['holm']<.05]
        print(m,'baseline wins',sum(r['control']!='gtca' for r in wins),
              'vs GTCA',sum(r['control']=='gtca' for r in wins))
