"""Paired development evaluation and conditional replication decisions."""
import csv
from collections import defaultdict
from itertools import product
from time import perf_counter

import numpy as np
import torch

from . import stage4 as prior
from .mapping_evaluation import kinematics
from .scale_evaluation import PRIOR
from .stage4_metrics import CORE, GUARDS, aggregate, compare, masks, measure
from .stage5_data import ARCHIVE, CFG, SPEEDS, check_predictions, read_cache
from .stage5_features import analyze_person
from .stage5_training import shuffled

PEOPLE = CFG['subjects']
SEEDS = CFG['seeds']
WINDOWS = (100,200,400,600)
CANDIDATES = {'B5':'W200','B6':'M2',**{f'C{ms}':'C200' for ms in (100,400,600)}}


def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def scope():
    context = prior.context(prior.M['spec'])
    return (context[0], prior.read_json(context[1]['dataset_manifest']),
            prior.read_json(PRIOR/'manifest.json')['thresholds'])


def features(run, cache):
    _, source, limits = scope()
    prior.setup('cuda')
    root = run/'A'
    root.mkdir(exist_ok=True)
    for person in PEOPLE:
        done = root/person/'neighbors.csv'
        if done.is_file():
            continue
        meta, tr, va = read_cache(cache,person)
        angle, accel, _, _ = kinematics(person,va,source)
        regions = masks(va,tr,angle,accel,limits[person+'/W200/all'])
        analyze_person(root,person,meta,tr,va,regions[1])
    for table in ('coverage','probes','trial_probe','residual_links','residual_bins','neighbor_local','local_probe','distance_fit'):
        prior.save(root/f'{table}.csv',[row for person in PEOPLE for row in csv_rows(root/person/f'{table}.csv')])


def checkpoint_cost(model, meta, seed, folder, va, width, valid_counts):
    net,_ = prior.make(model,meta,{},seed)
    net.sequence_length = width//10
    net.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True)['state_dict'])
    net.eval().cuda()
    x = prior.tensor(model,dict(x=va['x'][..., -width//10:]),meta)
    with torch.no_grad():
        predicted = torch.cat([net(c)[:,0] for part in x.split(valid_counts) for c in part.split(256)]).cpu().numpy()
        np.testing.assert_allclose(predicted,check_predictions(folder,va,True),rtol=0,atol=1e-5)
    return net,x


def gather_scores(run, cache, conditional_window=None, m2=False):
    output = defaultdict(list)
    window_archive, source, limits = scope()
    prior.setup('cuda')
    for person in PEOPLE:
        meta, tr, va = read_cache(cache,person)
        angle, accel, _, events = kinematics(person,va,source)
        regions = masks(va,tr,angle,accel,limits[person+'/W200/all'])
        valid_counts = [int(sum(va['trial']==s)) for s in SPEEDS]
        for seed in SEEDS:
            def score(model,rule,pred,single=False):
                measure(output,dict(subject=person,seed=seed,model=model,rule=rule),va,pred,regions,events,single)
            for model in ('W200','M2','M2+L4'):
                orig = prior.archived(model,person,seed)
                score(model,'equal',check_predictions(orig,va,legacy=model=='W200',original=True))
            for model in ('W200','K1','K2')+ (('M2','K3','K4') if m2 else ()):
                folder = ARCHIVE/model/person/f'seed_{seed}'
                info = prior.completed(folder)
                if model in ('K3','K4'):
                    from .stage5_data import check_selection
                    check_selection(folder/'validation.csv',info['selection'],SPEEDS)
                    plan = np.load(run/'plans'/person/f'{seed}.npy')
                    from .window_common import array_hash
                    assert info['schedule']==array_hash(plan)
                    if model=='K4':
                        with np.load(folder/'training.npz') as z:
                            assert z['exposure'].sum()==106666
                for rule in info['selection']:
                    score(model+'_D',rule,check_predictions(folder,va,rule=rule),single=model.startswith('K'))
                with np.load(folder/'training.npz') as trace:
                    output['fit_cost'].append(dict(model=model+'_D',subject=person,seed=seed,steps=5000,
                        seconds=5*info['ms'],params=info['parameters'],peak_mib=info['peak'],infer_us=np.nan,
                        grad_norm=trace['before'].mean(),clip_fraction=info['clip'],physical=trace['physical'].mean()))
            for width in WINDOWS:
                folder = window_archive/'fits'/f'W{width}'/person/f'seed_{seed}'
                score(f'C{width}','equal',check_predictions(folder,va,True))
                net,x = checkpoint_cost('W200',meta,seed,folder,va,width,valid_counts)
                info = prior.completed(folder)['fit']
                output['fit_cost'].append(dict(model=f'C{width}',subject=person,seed=seed,steps=info['completed_updates'],
                    seconds=info['train_seconds'],params=info['parameter_count'],
                    peak_mib=info['cuda_peak_allocated_bytes']/2**20,
                    infer_us=1e6*info['inference_export_seconds']/info['inference_windows'],
                    grad_norm=np.nan,clip_fraction=np.nan,physical=np.nan))
                if width==conditional_window:
                    with torch.no_grad():
                        occluded = x.clone()
                        old = width//10-20
                        occluded[..., :old] = prior.gpu(meta['scaler']['mean']).reshape(1,3,2,1)
                        raw = torch.cat([net(c)[:,0] for part in occluded.split(valid_counts) for c in part.split(256)])
                        score(f'C{width}_mask','equal',raw.cpu().numpy())
                        variants = []
                        for i in range(3):
                            perm = shuffled(x,np.random.default_rng([41217,i,52]))
                            v = torch.cat([net(c)[:,0] for part in perm.split(valid_counts) for c in part.split(256)])
                            variants.append(v)
                        score(f'C{width}_shuffle','equal',torch.stack(variants).mean(0).cpu().numpy())
            stages = CFG['fixed_training'][:-2]
            if conditional_window:
                stages += [f'C5{conditional_window}']
            if m2:
                stages += ['D3M2M','D3M2S']
            for model in stages:
                folder = run/'fits'/model/person/f'seed_{seed}'
                info = prior.completed(folder)
                if not info:
                    continue
                single = model in ('D1S','D2S','D3M2S')
                for rule in info['selection']:
                    score(model,rule,check_predictions(folder,va,rule=rule),single)
                output['fit_cost'].append(dict(model=model,subject=person,seed=seed,steps=info['steps'],seconds=info['seconds'],
                    params=info['parameters'],peak_mib=info['peak_mib'],infer_us=info['inference_us_per_window'],
                    grad_norm=info['grad_norm'],clip_fraction=info['clip_fraction'],physical=info['physical']))
    return output


def contrast(output, arrays, candidate, reference, screen=False):
    rows = {}
    for (table, model, rule, metric), values in arrays.items():
        key = table,reference,rule,metric
        if model!=candidate or rule!='equal' or key not in arrays or table=='calibration':
            continue
        row = dict(model=candidate,reference=reference,table=table,metric=metric,**compare(values,arrays[key],PEOPLE))
        output['paired'].append(row)
        if table=='metrics':
            rows[metric] = row
    if not screen:
        return {}
    status = {}
    for k,lim in {'slow.rmse':-5,'low.nrmse':-5,**GUARDS}.items():
        row = rows.get(k,{})
        change = (row.get('delta',np.nan)*100 if k=='slow.turn_miss' else -row.get('improvement',np.nan))
        status[k] = bool(row.get('n')==len(PEOPLE) and change<=lim and (lim>=0 or row['decrease']>=4))
        output['guards'].append(dict(model=candidate,reference=reference,metric=k,change=change,limit=lim,
            improved=row.get('decrease',0),n=row.get('n',0),passed=status[k]))
    output['screening'].append(dict(model=candidate,reference=reference,slow_gain=status['slow.rmse'],
        low_gain=status['low.nrmse'],violations=','.join(k for k in GUARDS if not status[k]),
        passed=(status['slow.rmse'] or status['low.nrmse']) and all(status[k] for k in GUARDS),
        c5_eligible=status['low.nrmse'] and all(status[k] for k in GUARDS)))
    return status


def window_interactions(arrays):
    rows = []
    for old,new in ((100,200),(200,400),(400,600)):
        for key in ('slow.rmse','overall.rmse','low.rmse','high.rmse','low.nrmse','low.rje','low.diff_corr',
                    'low.pred_diff','slow.turn_miss','slow.turn_ms','fast.peak_ms','fast.peak_mae'):
            a,b = [arrays['metrics',f'C{w}','equal',key] for w in (new,old)]
            rows.append(dict(old_ms=old,new_ms=new,comparison=key,**compare(a,b,PEOPLE)))
        low_a,low_b,high_a,high_b = [arrays['metrics',f'C{w}','equal',g+'.rmse']
            for g,w in product(('low','high'),(old,new))]
        low = 100*(low_a-low_b)/low_a
        high = 100*(high_a-high_b)/high_a
        rows.append(dict(old_ms=old,new_ms=new,comparison='low_minus_high_RMSE_gain_pp',**compare(low,high,PEOPLE)))
    return rows


def matched(output, arrays, base='W200'):
    basem, bases, full = ('W200_D','K2_D','K1_D') if base=='W200' else ('M2_D','K4_D','K3_D')
    variants = [(1,basem,bases),(5,'D1M','D1S'),('none','D2M','D2S')] if base=='W200' else [
        (1,basem,bases),('selected','D3M2M','D3M2S')]
    decisions = {}
    missing = np.full((len(PEOPLE),len(SEEDS)),np.nan)
    for clip, mm, ss in variants:
        decisions[clip] = {}
        for rule, group in product(('endpoint','slow','equal'),('slow.rmse','slow_low.rmse')):
            rs = 'endpoint' if rule=='endpoint' else 'slow'
            def get(model, selection, label):
                return arrays.get(('metrics',model,selection,label),missing)
            bm,bs = get(basem,rule,group),get(bases,rs,group)
            m,s = get(mm,rule,group),get(ss,rs,group)
            old_gap, new_gap = bm-bs,m-s
            old = compare(old_gap,np.zeros_like(old_gap),PEOPLE)
            shrink = compare(old_gap,new_gap,PEOPLE)
            for label,a,b in (('D_match',m,s),('D_full',m,get(full,rs,group)),('reduction',old_gap,new_gap),
                              ('mixed_change',m,bm),('single_change',s,bs)):
                if label=='D_full' and clip!=1:
                    continue
                output['matched_summary'].append(dict(backbone=base,clip=clip,rule=rule,metric=group,comparison=label,**compare(a,b,PEOPLE)))
            for i,person in enumerate(PEOPLE):
                for j,seed in enumerate(SEEDS):
                    output['single_mixed'].append(dict(backbone=base,clip=clip,rule=rule,metric=group,subject=person,seed=seed,
                        mixed=m[i,j],single=s[i,j],d_match=new_gap[i,j],reference_gap=old_gap[i,j],reduction=old_gap[i,j]-new_gap[i,j]))
            if rule!='endpoint' or clip==1:
                continue
            mixed_low = compare(get(mm,rule,'low.rmse'),get(basem,rule,'low.rmse'),PEOPLE)
            single = compare(s,bs,PEOPLE)
            high = compare(get(mm,rule,'high.rmse'),get(basem,rule,'high.rmse'),PEOPLE)
            passed = bool(shrink['n']==len(PEOPLE) and old['delta']>0 and shrink['increase']>=4
                and shrink['seed0']>0 and shrink['seed1']>0 and mixed_low['delta']<=0 and single['delta']<=0
                and high['improvement']>=-5)
            decisions[clip][group] = passed
    return decisions


def gradients(run):
    root = run/'D'
    root.mkdir(exist_ok=True)
    tables = defaultdict(list)
    for model, person, seed in product(('ReplayW200','ReplayM2'),PEOPLE,SEEDS):
        folder = run/'fits'/model/person/f'seed_{seed}'
        info = prior.completed(folder)
        if info:
            tables['replay'].append({k:v for k,v in info.items() if k not in ('files','selection')})
            for name in ('gradient','update_projection'):
                tables[name].extend(csv_rows(folder/f'{name}.csv'))
    for name, rows in tables.items():
        prior.save(root/f'{name}.csv',rows)


def assess(run, tables):
    arrays = aggregate(tables,PEOPLE,SEEDS)
    for model, reference in CANDIDATES.items():
        contrast(tables,arrays,model,reference,screen=True)
        for alternate in ('W200','M2','M2+L4'):
            if reference!=alternate:
                contrast(tables,arrays,model,alternate)
    tables['interaction'] = window_interactions(arrays)
    return arrays,matched(tables,arrays)


def evaluate(run, cache, parallel, jobs, *, include_features=True):
    tables = gather_scores(run,cache)
    _, criteria = assess(run,tables)
    window = next((ms for ms in (400,600) if next(r['c5_eligible'] for r in tables['screening'] if r['model']==f'C{ms}')),None)
    m2_clip = next((c for c in (5,'none') if all(criteria[c].values()) and criteria[c]),None)
    if window:
        jobs(run,cache,[f'C5{window}'],parallel)
    if m2_clip is not None:
        jobs(run,cache,['D3M2M','D3M2S'],parallel,m2_clip=None if m2_clip=='none' else m2_clip)
    if window or m2_clip is not None:
        tables = gather_scores(run,cache,window,m2_clip is not None)
        arrays, criteria = assess(run,tables)
        if window:
            for name in (f'C5{window}',f'C{window}_mask',f'C{window}_shuffle'):
                contrast(tables,arrays,name,f'C{window}')
        if m2_clip is not None:
            matched(tables,arrays,'M2')
    dest = run/'evaluation'
    dest.mkdir(exist_ok=True)
    croot = run/'C'
    croot.mkdir(exist_ok=True)
    droot = run/'D'
    droot.mkdir(exist_ok=True)
    for table,rows in tables.items():
        root = croot if table=='interaction' else droot if table in ('single_mixed','matched_summary') else dest
        prior.save(root/f'{table}.csv',rows)
    prior.save(croot/'window_metrics.csv',[r for r in tables['metrics'] if r['model'].startswith('C')])
    prior.save(dest/'events.csv',[{k:v for k,v in r.items() if k in ('subject','seed','model','rule','group')
        or k.startswith(('turn_','peak_'))} for r in tables['metrics'] if r['group'] in SPEEDS])
    if window:
        prior.save(croot/'order_control.csv',[r for r in tables['paired'] if r['reference']==f'C{window}'])
    prior.atomic_json(run/'decisions.json',dict(C5=window,D_M2=m2_clip,clip_decisions=criteria,
        screening=tables['screening'],test_access=False))
    gradients(run)
    if include_features:
        features(run,cache)
