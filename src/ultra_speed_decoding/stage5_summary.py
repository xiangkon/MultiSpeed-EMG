"""Subject-level summaries for Stage V feature and gradient diagnostics."""
from collections import defaultdict
from itertools import product

import numpy as np

from . import stage4 as prior
from .stage4_metrics import compare
from .stage5_data import CFG
from .stage5_evaluation import csv_rows

PEOPLE = CFG['subjects']


def average(rows, key):
    values = np.array([float(r[key]) for r in rows])
    return float(np.nanmean(values)) if np.isfinite(values).any() else np.nan


def summary(rows, fields, columns):
    bins = defaultdict(list)
    for row in rows:
        bins[tuple(row[k] for k in fields)].append(row)
    result = []
    for tags, records in bins.items():
        for field in columns:
            a = np.full((len(PEOPLE),1),np.nan)
            for i,p in enumerate(PEOPLE):
                a[i,0] = average([r for r in records if r['subject']==p],field)
            s = compare(a,np.zeros_like(a),PEOPLE)
            result.append(dict(**dict(zip(fields,tags)),metric=field,n=s['n'],value=s.get('value',np.nan),
                lo=s.get('lo',np.nan),hi=s.get('hi',np.nan),**dict(zip(PEOPLE,a[:,0]))))
    return result


def pair(rows, factor, categories, fields, columns):
    source = summary(rows,[factor,*fields],columns)
    bins = {(r[factor],*(r[f] for f in fields),r['metric']):r for r in source}
    result = []
    for key,row in bins.items():
        if key[0]!=categories[0] or (categories[1],*key[1:]) not in bins:
            continue
        other = bins[categories[1],*key[1:]]
        a,b = [np.array([r[p] for p in PEOPLE])[:,None] for r in (other,row)]
        stats = compare(a,b,PEOPLE)
        stats.pop('seed0',None)
        result.append(dict(candidate=categories[1],reference=categories[0],**{f:row[f] for f in fields},
                           metric=row['metric'],**stats))
    return result


def features(root):
    source = {
        'coverage': (['representation','mode','speed_bin','pool'],['coverage','mae','gap_25','speed_sd','magnitude_bias']),
        'probes': (['representation','target','fit','group'],['rmse','mae']),
        'trial_probe': (['representation'],['balanced_accuracy']),
        'neighbor_local': (['representation','pool','group'],['order','gap_mae']),
        'local_probe': (['representation','fit','group','target'],['order','gap_mae']),
        'residual_links': (['model','group','feature','target'],['spearman','partial']),
    }
    comparisons = []
    means = []
    for name,(fields,columns) in source.items():
        data = csv_rows(root/f'{name}.csv')
        means.extend(dict(table=name,**r) for r in summary(data,fields,columns))
        if 'representation' in fields:
            comparisons.extend(dict(table=name,**r) for r in pair(data,'representation',('TD','TD+'),fields[1:],columns))
        if name=='coverage':
            td = [r for r in data if r['representation']=='TD']
            comparisons.extend(dict(table=name,**r) for r in pair(td,'pool',('same','cross'),['mode','speed_bin'],columns))
    prior.save(root/'summary.csv',means)
    prior.save(root/'paired.csv',comparisons)
    process = []
    for person in PEOPLE:
        rows = [r for r in csv_rows(root/person/'query_coverage.csv') if r['representation']=='TD']
        for mode, trial, speed_bin in product(('main','all_pool','acceleration','same_bin','random'),
                ('slow','normal','fast'),range(4)):
            panel = [r for r in rows if r['mode']==mode and r['trial']==trial and int(r['speed_bin'])==speed_bin]
            included = sum(r['eligible']=='True' for r in panel)
            process.append(dict(subject=person,mode=mode,trial=trial,speed_bin=speed_bin,eligible=included,
                total=len(panel),stationary=sum(r['reason']=='stationary' for r in panel),
                short_same=sum('same' in r['reason'] for r in panel),short_cross=sum('cross' in r['reason'] for r in panel)))
    prior.save(root/'coverage_by_trial.csv',process)


def gradients(root):
    rows = csv_rows(root/'gradient.csv')
    for r in rows:
        cos = float(r['cosine'])
        r['negative'] = float(cos<0) if np.isfinite(cos) else np.nan
    fields = ['model','parameter_group','first','second']
    cols = ['norm_first','norm_second','norm_ratio','cosine','negative','weighted_share','gradient_relative_error']
    prior.save(root/'gradient_summary.csv',summary(rows,fields,cols))
    prior.save(root/'gradient_by_step.csv',summary(rows,fields+['step'],cols))
    rows = csv_rows(root/'update_projection.csv')
    for r in rows:
        r['mse_change'] = float(r['physical_mse_after'])-float(r['physical_mse_before'])
        value = float(r['descent'])
        r['negative_projection'] = float(value<0) if np.isfinite(value) else np.nan
    fields = ['model','parameter_group','clip','speed_group']
    cols = ['descent','delta_norm','negative_projection','mse_change']
    prior.save(root/'update_summary.csv',summary(rows,fields,cols))
    prior.save(root/'update_by_step.csv',summary(rows,fields+['step'],cols))


def finish(run):
    from .stage5_figures import figures
    features(run/'A')
    gradients(run/'D')
    figures(run)
    paths = [*run.glob('A/*.csv'),*run.glob('B/*'),*run.glob('C/*.csv'),*run.glob('D/*.csv'),
             *run.glob('evaluation/*.csv'),*run.glob('*.json')]
    for p in (prior.ROOT/'docs/report/figures'/run.name).glob('*.png'):
        paths.append(p)
    code = sorted(p for p in (prior.ROOT/'src/ultra_speed_decoding').glob('stage5*.py'))
    code.append(prior.ROOT/'scripts/ultra_speed_stage5.py')
    prior.atomic_json(run/'analysis_manifest.json',dict(end=prior.stamp(),test_access=False,
        code={str(p.relative_to(prior.ROOT)):prior.sha256(p) for p in code},
        files={str(p.relative_to(prior.ROOT)):prior.sha256(p) for p in paths if p.is_file()}))
