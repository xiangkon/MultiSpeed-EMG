"""Shared physical metrics, subject-paired summary and fixed signed rank tests."""
from collections import defaultdict
from itertools import product
import numpy as np
from scipy.stats import rankdata
from .stage4 import V, PEOPLE, SPEEDS
from .mapping_evaluation import (groups, metrics, local, paired_windows, event_metrics, motion_states, save, rms, mean)

CORE = ['slow.rmse','normal.rmse','fast.rmse','overall.rmse','stationary.rmse','low.rmse',
        'low.nrmse','low.rje','medium.rmse','high.rmse','slow_low.rmse','nonturn_low.rmse','slow.turn_miss']
GUARDS = {'low.rmse':0,'normal.rmse':5,'fast.rmse':5,'medium.rmse':5,'high.rmse':5,
          'stationary.rmse':5,'low.rje':5,'slow.turn_miss':5}


def masks(d,train,angle,accel,limits):
    straight = np.zeros(len(d['y']),bool)
    for t in SPEEDS:
        at = d['trial']==t
        straight[at] = motion_states(d['time'][at],d['y'][at],d['speed_bin'][at],.2)[0]['straight_low']
    edges = np.quantile(abs(train['y'][train['speed_bin']>0]),np.arange(1,10)/10)
    return dict(groups(d,straight)),paired_windows(d,angle,accel,limits),edges


def measure(tables,tag,d,p,m,events,single=False):
    p = p.astype(float)
    assert np.isfinite(p).all() and p.shape==d['y'].shape
    regions,pairs,edges = m
    for g,at in regions.items():
        if single and not g.startswith('slow'):
            continue
        row = metrics(d,p,g,at)
        if g in SPEEDS:
            row.update(event_metrics(d,p,at,events[g]))
        tables['metrics'].append(dict(**tag,group=g,**row))
    for g,indices in pairs.items():
        if single and not g.startswith('slow'):
            continue
        i,j = indices.T
        x = abs(d['y'][j])-abs(d['y'][i])
        z = (abs(p[j])-abs(p[i]))*np.sign(x)
        slope = np.dot(z,abs(x))/np.dot(x,x) if len(x) else np.nan
        tables['local'].append(dict(**tag,group=g,**local(d,p,indices),slope=slope,
                                   fit_rms=rms(z-slope*abs(x)) if len(x) else np.nan))
    bins = np.digitize(abs(d['y']),edges)
    for b in range(10):
        at = (bins==b)&(d['speed_bin']>0)
        if single:
            at &= regions['slow']
        tables['calibration'].append(dict(**tag,group=str(b),n=int(at.sum()),lower=edges[b-1] if b else 0.,
                 upper=edges[b] if b<9 else np.nan,actual=mean(abs(d['y'][at])),predicted=mean(abs(p[at]))))


def exact(d):
    d = d[d!=0]
    if not len(d):
        return 1.
    ranks = rankdata(abs(d),method='average')
    sums = np.asarray(list(product((0,1),repeat=len(d))))@ranks
    return float((sums<=ranks[d>0].sum()).mean())


def compare(a,b,people):
    # Candidate minus reference. Include a person only with both complete seed panels.
    mask = np.isfinite(a-b).all(1)
    a,b = a[mask],b[mask]
    labels = np.array(people)[mask]
    n = len(a)
    if not n:
        return dict(n=0)
    diff = a-b
    d = diff.mean(1)
    samples = np.random.default_rng(V['rng']).integers(0,n,(V['bootstrap'],n))
    lo,hi = np.quantile(d[samples].mean(1),[.025,.975])
    rel = np.divide(100*d,b.mean(1),out=np.full(n,np.nan),where=b.mean(1)!=0)
    return dict(n=n,base=b.mean(),value=a.mean(),delta=d.mean(),improvement=-100*d.mean()/b.mean() if b.mean() else np.nan,
                mean_person_improvement=-rel.mean() if np.isfinite(rel).all() else np.nan,
                decrease=int(sum(d<0)),increase=int(sum(d>0)),lo=lo,hi=hi,
                dz=d.mean()/d.std(ddof=1) if n>1 and d.std()>0 else np.nan,
                **{f'seed{i}':v for i,v in enumerate(diff.mean(0))},**dict(zip(labels,d)),
                **{'pct_'+k:v for k,v in zip(labels,rel)})


def aggregate(tables,people,seeds):
    arrays = {}
    for table in ['metrics','local','calibration','scale']:
        for row in tables.get(table,[]):
            for f,v in row.items():
                if f in ('subject','seed','rule','model','group'):
                    continue
                key = (table,row['model'],row['rule'],row['group']+'.'+f)
                if key not in arrays:
                    arrays[key] = np.full((len(people),len(seeds)),np.nan)
                arrays[key][people.index(row['subject']),seeds.index(row['seed'])] = v
    for (table,n,r,k),a in arrays.items():
        keep = np.isfinite(a).all(1)
        if not keep.any():
            continue
        tables['means'].append(dict(table=table,model=n,rule=r,metric=k,n=int(keep.sum()),value=a[keep].mean(),
                                **{f'seed{i}':v for i,v in enumerate(a[keep].mean(0))},**dict(zip(people,a.mean(1)))))
    return arrays


def assess(tables,arrays,people,n,b,cohort='dev',idx=None,screen=True):
    if idx is None:
        idx = np.arange(len(people))
    selected = [people[i] for i in idx]
    tags = dict(cohort=cohort,model=n,ref=b)
    results = {}
    primary = []
    for (kind,name,r,k),a in arrays.items():
        if name!=n or r!='equal' or (kind,b,r,k) not in arrays:
            continue
        if cohort=='dev' and (kind!='metrics' or k not in CORE+['low.over','low.direction','low.wrong','high.under','low.diff_corr']):
            continue
        ref = arrays[kind,b,r,k][idx]
        row = dict(**tags,table=kind,metric=k,**compare(a[idx],ref,selected))
        if kind=='metrics':
            results[k] = row
            if cohort=='all' and k in V['primary']:
                d = (a[idx]-ref).mean(1)
                assert np.isfinite(d).all()
                row.update(p=exact(d),nonzero=int(sum(d!=0)))
                primary.append(row)
        tables['paired'].append(row)
    if primary:
        assert len(primary)==3
        adjusted = 0.
        for j,row in enumerate(sorted(primary,key=lambda x:x['p'])):
            adjusted = max(adjusted,min(1.,row['p']*(3-j)))
            row['holm'] = adjusted
    if not screen:
        return
    required = 8 if cohort=='all' else 4
    passed = False
    failed = []
    for k,limit in {'slow.rmse':-5,'low.nrmse':-5,**GUARDS}.items():
        row = results[k]
        assert row['n']==len(selected)
        change = -row['improvement'] if k!='slow.turn_miss' else row['delta']*100
        benefit = limit<0
        ok = change<=limit and (not benefit or row['decrease']>=required)
        if benefit:
            passed |= ok
        elif not ok:
            failed.append(k)
        tables['guards'].append(dict(**tags,metric=k,change=change,limit=limit,margin=limit-change,
                                     improved=row['decrease'],meets=ok))
    tables['screening'].append(dict(**tags,benefit=passed,violations=','.join(failed),passed=passed and not failed))


def store_tables(root,tables):
    for k,rows in tables.items():
        if rows:
            save(root,k,rows)
