"""Reproduce the 5,000-step comparison of MSE and the default GTCA objective."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
import numpy as np
from src.gtca_mse_15k import ROOT,u,protocol,inputs,model,scaler,sampling,array_hash,fit
from src.gtca_15k_evaluation import predict,check_fit,scores,write_csv,holm
from src.pyramid_evaluation import summarize
from src.ultra_speed_decoding.l11_budget import SINGLE
from src.gtca_default import DEFAULT_LOSS, archived_loss

B = ROOT/'outputs/BHaM_2026/speed_decoding'
U = ROOT/'outputs/ULTra-MoCap/speed_decoding/experiments/l11_budget/ultra_direct_budget_v1_20261225'
PRIOR = ROOT/'outputs/gtca_15k/gtca_mse_v1_20261226'
FILES = [B/'bham_direct_singles_v1_20261226/metrics.csv',B/'bham_direct_l13_v1_20261226/metrics.csv',
         SINGLE/'gtca/subject_metrics.csv',U/'metrics.csv']


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def recover(run,name,old,cfg,speeds):
    torch.use_deterministic_algorithms(name=='ultra')
    verified = u.read_json(PRIOR/'evaluation.json')['hashes']
    hashes,metrics = {},{}
    net = model('gtca').cuda().eval()
    for s in cfg['subjects']:
        data = inputs(name,old,cfg,s,['train','val'])
        mean,scale = scaler(data['train'],speeds,'x')
        selected = {}
        for k in cfg['seeds']:
            key = f'{name}/fits/{s}/MSE_{k}.pt'
            source = PRIOR/key
            assert verified[key]==u.sha256(source)
            saved = torch.load(source,map_location='cpu',weights_only=True)
            prefix,digest = sampling(data,speeds,cfg,k)
            check_fit(saved,(s,'gtca','mixed',k),digest,(mean,scale),mixed_mse=True)
            best = min(saved['history'][:100],key=lambda r:r[2])
            if best[0] not in saved['states']:
                source = run/key
                if name=='bham':
                    source = ROOT/'outputs/gtca_mse_l13/gtca_mse_l13_v1_20261226'/key
                    assert u.sha256(source)==u.read_json(source.parents[3]/'evaluation.json')['hashes'][source.relative_to(ROOT).as_posix()]
                if not source.exists():
                    plan = (prefix,array_hash(prefix),mean,scale)
                    new = fit(data,plan,None,dict(cfg,model='gtca',updates=5000),k,'MSE',[5000],
                              speeds=speeds,mse_model=lambda:model('gtca'))
                    new.update(subject=s,model='gtca',condition='mixed',mean=torch.from_numpy(mean),
                               scale=torch.from_numpy(scale))
                    source.parent.mkdir(parents=True,exist_ok=True)
                    with TemporaryDirectory(dir=source.parent) as tmp:
                        temp = Path(tmp)/source.name
                        torch.save(new,temp)
                        temp.rename(source)
                saved = torch.load(source,map_location='cpu',weights_only=True)
                assert saved['schedule_sha256']==array_hash(prefix) and len(saved['history'])==100
                best = min(saved['history'],key=lambda r:r[2])
            assert best[0]<=5000 and saved['states'][best[0]]['target_scale'].item()==1.
            hashes[source.relative_to(ROOT).as_posix()] = u.sha256(source)
            pred = predict(net,saved,best[0],data['val'],speeds,'gtca')
            for j,v in enumerate(speeds):
                np.testing.assert_allclose(scores(data['val'][v]['y'],pred[j])['rmse']**2,best[j+3],
                                           rtol=1e-5,atol=1e-7)
            selected[k] = saved,best[0]
        test = inputs(name,old,cfg,s,['test'])['test']
        for k,(saved,step) in selected.items():
            pred = predict(net,saved,step,test,speeds,'gtca')
            for j,v in enumerate(speeds):
                metrics[s,k,v] = scores(test[v]['y'],pred[j])
        print(s,flush=True)
    return hashes,metrics


def compare(run):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(False)
    configs = {n:dict(protocol(n)[2],updates=5000) for n in ('bham','ultra')}
    paths = [*FILES,Path(__file__),ROOT/'scripts/gtca_mse_comparison.py',PRIOR/'evaluation.json',
             PRIOR/'manifest.json',ROOT/'src/gtca_15k.py',ROOT/'src/ultra_speed_decoding/l11_budget.py']
    paths.extend([ROOT/'src/gtca_default.py',ROOT/'configs/gtca_default.json'])
    record = dict(method='gtca_mse_comparison_5k_v3',mixed_loss=DEFAULT_LOSS,configs=configs,torch=str(torch.__version__),
                  device=torch.cuda.get_device_name(),hashes={p.relative_to(ROOT).as_posix():u.sha256(p) for p in paths})
    run.mkdir(parents=True,exist_ok=True)
    if (run/'manifest.json').exists():
        assert record==u.read_json(run/'manifest.json') and not (run/'evaluation.json').exists()
    else:
        u.write_json(run/'manifest.json',record)
    _,old,cfg,speeds = protocol('bham')
    hashes,mse = recover(run,'bham',old,cfg,speeds)
    rows,summary = [],[]
    singles,mixed_default = [{(r['subject'],int(r['seed']),r['speed']):r for r in read(p)} for p in FILES[:2]]
    for name in configs:
        if name=='ultra':
            source = read(FILES[2])
            singles = {(r['subject'],int(r['seed']),r['test_speed']):dict(r,windows=r['sample_count'])
                       for r in source if r['speed_bin']=='all' and r['condition']==r['test_speed']}
            _,old,cfg,speeds = protocol('ultra')
            extra,mse = recover(run,'ultra',old,cfg,speeds)
            hashes.update(extra)
            mixed_default = {(r['subject'],int(r['seed']),r['speed']):r for r in read(FILES[3])
                   if archived_loss(r['loss'])==DEFAULT_LOSS and int(r['limit'])==5000}
        assert singles.keys()==mixed_default.keys()==mse.keys()
        for code,results in [('MSE',mse),(DEFAULT_LOSS,mixed_default)]:
            sub = []
            for key,r in results.items():
                s,k,v = key
                a = singles[key]
                assert int(a['windows'])==int(r['windows'])
                if name=='ultra':
                    np.testing.assert_allclose(float(a['rmse']),float(mixed_default[key]['single']))
                sub.append(dict(dataset=name,subject=s,seed=k,speed=v,loss=code,
                                single=float(a['rmse']),mixed=float(r['rmse']),windows=int(a['windows'])))
            rows.extend(sub)
            group = summarize(sub,configs[name],protocol(name)[3],name)
            for r,p in zip(group[:-1],holm([z['p'] for z in group[:-1]])):
                r['holm'] = p
            summary.extend(dict(loss=code,**r) for r in group)
    for code in ['MSE',DEFAULT_LOSS]:
        group = [r for r in summary if r['speed']=='overall' and r['loss']==code]
        for r,p in zip(group,holm([z['p'] for z in group])):
            r['holm'] = p
    assert len(rows)==800 and len(hashes)==170
    for r in summary:
        print(r['dataset'],r['loss'],r['speed'],*[round(float(r[x]),7) for x in ('single','mixed','pct','holm')])
    write_csv(run/'metrics.csv',rows)
    write_csv(run/'summary.csv',summary)
    u.write_json(run/'evaluation.json',dict(hashes=hashes,metrics=u.sha256(run/'metrics.csv'),
                 summary=u.sha256(run/'summary.csv')))
