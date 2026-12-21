"""Paired, validation-only D/E evaluation of a completed mapping_stage2 run."""
import argparse
import csv
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

from src.preprocessing.emg import sha256
from src.visualization.ultra import COORDINATES
from .data import ROOT, SPEEDS, configured_path, read_json, write_json
from .low_speed_analysis import motion_states
from .mapping_models import permutations
from .mapping_protocol import audit_subject, combine, context, keys, load, plans, window
from .mapping_stage2 import completed, plan_file, task_path
from .mapping_training import keyed_rows
from .moe_evaluation import angle_events, response
from .training import new_run

GROUPS = ('stationary','low','medium','high')
NAN = float('nan')


def rms(x):
    return np.sqrt(np.mean(x**2)) if len(x) else NAN


def mean(x):
    return np.mean(x) if len(x) else NAN


def ratio(x,y):
    return x/y if abs(y)>1e-12 else NAN


def kinematics(subject, valid, data):
    angle = np.empty(len(valid['y']))
    acceleration = np.empty_like(angle)
    straight = np.zeros(len(angle),dtype=bool)
    events = {}
    config = data['config']
    for speed in SPEEDS:
        scope = data['scope'][subject][speed]
        segment = scope['splits']['validation']
        file = Path(data['data_root'])/subject/'Elbow Flexion'/'Processed IK'/(scope['trial']+'.csv')
        with file.open(encoding='utf-8-sig',newline='') as stream:
            reader = csv.reader(stream)
            column = next(reader).index(COORDINATES[3])
            first = float(next(reader)[0])
            start = round((segment['start_time']-first)*100)-1
            rows = islice(reader,start,start+segment['ik_segment_samples'])
            t, degrees = np.array([(float(r[0]),float(r[column])) for r in rows]).T
        at = valid['trial']==speed
        idx = valid['tick'][at]-round(t[0]*100)
        np.testing.assert_allclose(t[idx],valid['time'][at],rtol=0,atol=1e-8)
        theta = np.deg2rad(np.rad2deg(np.deg2rad(degrees)))
        args = theta, config['label_smoothing_frames'], config['label_polynomial_order']
        np.testing.assert_allclose(savgol_filter(*args,deriv=1,delta=.01)[idx],valid['y'][at],atol=1e-9)
        angle[at] = theta[idx]
        acceleration[at] = savgol_filter(*args,deriv=2,delta=.01)[idx]
        events[speed] = angle_events(t,degrees,segment,config)
        straight[at] = motion_states(t[idx],valid['y'][at],valid['speed_bin'][at],.2)[0]['straight_low']
    return angle,acceleration,straight,events


def paired_windows(valid, angle, acceleration, thresholds):
    """Reproduce stage 1 same-trial pairs, then retain Slow-low with and without common support."""
    trial, cycle = valid['trial'],valid['cycle_in_split']
    speed_scale, angle_scale, accel_scale = thresholds['scale']
    velocity = valid['y']/speed_scale
    phase = np.where(abs(acceleration)<=thresholds['phase_floor'],0,np.sign(velocity*acceleration))
    rng = np.random.default_rng(0)
    chosen = {}
    slow_pairs = []
    for group in (1,2,3):
        indices = np.flatnonzero(valid['speed_bin']==group)
        i,j = (indices[k] for k in np.triu_indices(len(indices),1))
        mask = ((trial[i]==trial[j]) & (cycle[i]!=cycle[j]) & (np.sign(velocity[i])==np.sign(velocity[j]))
                & (abs(angle[i]/angle_scale-angle[j]/angle_scale)<=.20)
                & (abs(acceleration[i]/accel_scale-acceleration[j]/accel_scale)<=.25) & (phase[i]==phase[j]))
        i,j = i[mask],j[mask]
        delta = abs(abs(velocity[i])-abs(velocity[j]))
        for b,(lo,hi) in enumerate(((.05,.1),(.1,.2),(.2,.3))):
            at = (delta>=lo) & ((delta<=hi) if b==2 else (delta<hi))
            used = np.zeros(len(velocity),int)
            pairs = []
            for a,c in rng.permutation(np.column_stack((i[at],j[at]))):
                if used[a]<3 and used[c]<3:
                    pairs.append((a,c))
                    used[[a,c]] += 1
                if len(pairs)==300:
                    break
            chosen[group,b] = np.asarray(pairs,dtype=int).reshape(-1,2)
            if group==1:
                slow_pairs.extend(pair for pair in pairs if trial[pair[0]]=='slow')
    shared = [min(len(chosen[g,b]) for g in (1,2,3)) for b in range(3)]
    result = {GROUPS[g]:np.concatenate([chosen[g,b][:shared[b]] for b in range(3)]) for g in (1,2,3)}
    result['slow_low'] = np.array(slow_pairs,int).reshape(-1,2)
    low = result['low']
    result['slow_low_shared'] = low[trial[low[:,0]]=='slow']
    return result


def groups(valid,straight):
    yield 'overall',np.ones(len(straight),bool)
    for i,label in enumerate(GROUPS):
        yield label,valid['speed_bin']==i
    yield 'nonturn_low',straight
    for speed in SPEEDS:
        at = valid['trial']==speed
        yield speed,at
        for i,label in enumerate(GROUPS):
            yield speed+'_'+label,at & (valid['speed_bin']==i)
        yield speed+'_nonturn_low',at & straight


def metrics(valid,pred,group,at):
    y,p = valid['y'][at],pred[at].astype(float)
    v,z = abs(y),abs(p)
    e = p-y
    amplitude = z-v
    moving = valid['speed_bin'][at]>0
    relative = not group.endswith('stationary')
    scale = rms(y) if relative else NAN
    trial = valid['trial'][at]
    cycles = valid['cycle_in_split'][at]
    adjacent = (np.diff(valid['tick'][at])==2) & (trial[1:]==trial[:-1])
    within = adjacent & (np.diff(cycles)==0)
    dy,dp = np.diff(y)[within],np.diff(p)[within]
    je = rms(dp-dy)
    legacy = rms(np.diff(e)[adjacent])
    row = dict(n=len(y),cycles=len(set(zip(trial,cycles))),pairs=int(within.sum()),legacy_pairs=int(adjacent.sum()))
    if not len(y) or (group.endswith('nonturn_low') and (len(y)<20 or within.sum()<10)):
        return row
    over = mean(np.maximum(amplitude,0)**2)
    under = mean(np.minimum(amplitude,0)**2)
    direction = mean(np.maximum(-4*y*p,0))
    mse = mean(e**2)
    np.testing.assert_allclose(over+under+direction,mse,rtol=1e-10,atol=1e-10)
    gain = ratio(mean((v-v.mean())*(z-z.mean())),v.var())
    intercept = z.mean()-gain*v.mean()
    corr = np.corrcoef(dy,dp)[0,1] if len(dy)>1 and dy.std()>0 and dp.std()>0 else NAN
    return dict(**row,rmse=rms(e),nrmse=ratio(rms(e),scale),je=je,rje=ratio(je,scale),
                legacy_je=legacy,legacy_rje=ratio(legacy,scale),pred_diff=rms(dp),true_diff=rms(dy),diff_corr=corr,
                over=over,under=under,direction=direction,over_share=ratio(over,mse),
                under_share=ratio(under,mse),direction_share=ratio(direction,mse),
                wrong=mean(p[moving]*y[moving]<0),zero=mean(p==0),bias=mean(amplitude),
                rms_ratio=ratio(rms(p),rms(y)),gain=gain,intercept=intercept,sd=v.std(),
                residual=rms(z-intercept-gain*v))


def local(valid,pred,pairs):
    i,j = pairs.T
    true = abs(valid['y'])
    sign = np.sign(true[j]-true[i])
    dv = abs(true[j]-true[i])
    dp = (abs(pred[j])-abs(pred[i]))*sign
    err = dp-dv
    good = dp>0
    return dict(n=len(i),windows=len(np.unique(pairs)),cycles=len(set(zip(valid['trial'][pairs.ravel()],
                    valid['cycle_in_split'][pairs.ravel()]))),order=mean(good+.5*(dp==0)),gap_mae=mean(abs(err)),
                gap_bias=mean(err),amplified=mean(err>0),compressed=mean(err<0),gap_rms=rms(err),
                gain_correct=np.median(dp[good]/dv[good]) if good.any() else NAN)


def event_metrics(valid,pred,at,reference):
    rows = response(valid['time'][at],valid['y'][at],pred[at],reference)
    result = {}
    for event in ('turn','peak'):
        eligible = [r for r in rows if r['event']==event and r['eligible']]
        matched = [r for r in eligible if r['matched']]
        result.update({event+'_total':len(eligible),event+'_matched':len(matched),
                       event+'_missed':len(eligible)-len(matched),
                       event+'_miss':ratio(len(eligible)-len(matched),len(eligible)),
                       event+'_ms':mean([1000*abs(r['time_difference_s']) for r in matched])})
        if event=='peak':
            result['peak_mae'] = mean([abs(r['amplitude_difference']) for r in matched])
    return result


def predictions(run,manifest,subject,seed,train,valid):
    source = next(r for r in manifest['E0'] if r['subject']==subject and r['seed']==seed)
    if manifest['reuse_E0']:
        base = ROOT/source['source']
        for file,expected in source['files'].items():
            assert sha256(base/file)==expected
        with np.load(base/'validation_predictions.npz') as old:
            for k,v in [('trial_id','trial_id'),('cycle_in_split','cycle_in_split'),('ik_tick','tick'),
                        ('actual_rad_s','y'),('speed_bin','speed_bin')]:
                np.testing.assert_array_equal(old[k],valid[v])
            yield 'E0','equal','orig',0,old['predicted_rad_s']
    for phase in ('D','heads','E'):
        path = task_path(run,phase,subject,seed)
        record = completed(path)
        assert record and len(record['rows'])==(4 if phase=='heads' else 3 if phase=='D' or manifest['reuse_E0'] else 4)
        fits = record['rows']
        if phase!='E':
            assert len({r['initialization_sha256'] for r in fits})==1
        else:
            assert fits[-1]['initialization_sha256']==fits[-2]['initialization_sha256']
            assert fits[-1]['parameters']==fits[-2]['parameters']==115105
            assert next(r for r in fits if r['model']=='E1')['initialization_sha256']==source['initialization_sha256']
            settings = manifest['spec']['E']
            with np.load(path/'E1/permutations.npz') as bank:
                for stream,key,n in [(1,'selection',5),(2,'evaluation',10)]:
                    np.testing.assert_array_equal(bank[key],permutations(keyed_rows(valid),settings,subject,stream,n))
        for fit in fits:
            head = fit['model']
            model = fit.get('encoder',head)
            folder = path/model/head if phase=='heads' else path/model
            assert fit['steps']==5000 and fit['denominator']==64
            if phase!='E':
                assert fit['slow_exposures']==(320000 if model=='D0' else 106667)
            with (folder/'selection_history.csv').open(encoding='utf-8-sig',newline='') as file:
                history = list(csv.DictReader(file))
            assert [int(r['step']) for r in history]==list(range(50,5001,50))
            assert int(min(history,key=lambda r:float(r['criterion_'+fit['primary']]))['step'])==fit['selected_step']
            rules = [fit['primary'],'endpoint']
            if head in ('D2','H-M'):
                rules.append('equal')
            for rule in rules:
                with np.load(folder/f'{rule}_validation.npz') as file:
                    for k,v in keys(valid).items():
                        np.testing.assert_array_equal(file[k],v)
                    pred = file['predicted_rad_s']
                assert pred.shape==((10,len(valid['y'])) if model=='E1' else (len(valid['y']),))
                for repeat,p in enumerate(np.atleast_2d(pred)):
                    yield model,rule,head if phase=='heads' else 'orig',repeat,p
        if phase=='heads':
            for model in ('D1','D2'):
                for rule in ('slow','endpoint'):
                    folder = path/model/rule
                    with np.load(folder/'validation_Z2.npz') as z, np.load(folder/'ridge.npz') as archive:
                        for k,v in [('trial_id','trial_id'),('cycle_in_split','cycle_in_split'),('ik_tick','tick'),
                                    ('actual_rad_s','y')]:
                            np.testing.assert_array_equal(archive[k],valid[v])
                        for key in archive.files:
                            if key.endswith('_prediction'):
                                label = key.removesuffix('_prediction')
                                weights = archive[label+'_weights']
                                p = archive[key]
                                np.testing.assert_allclose(z['Z2']@weights[:-1]+weights[-1],p,atol=1e-7)
                                yield model,rule,label,0,p


def evaluate(run,stage1):
    manifest = read_json(run/'manifest.json')
    spec = manifest['spec']
    ctx = context(spec)
    data = read_json(ctx[1]['dataset_manifest'])
    prior = read_json(stage1/'manifest.json')
    tables = defaultdict(list)
    for subject in spec['subjects']:
        training, validation, scaler = load(ctx,subject)
        train,valid = combine(training),combine(validation)
        tables['audit'].extend(audit_subject(ctx,subject,training,validation,scaler))
        angle,accel,straight,events = kinematics(subject,valid,data)
        pairs = paired_windows(valid,angle,accel,prior['thresholds'][subject+'/W200/all'])
        boundaries = np.quantile(abs(train['y'][train['speed_bin']>0]),np.arange(1,10)/10)
        bins = np.digitize(abs(valid['y']),boundaries)
        for split,d in [('train',train),('validation',valid)]:
            with np.load(run/'sampling'/subject/f'{split}_keys.npz') as saved:
                for key,values in keys(d).items():
                    np.testing.assert_array_equal(saved[key],values)
        for seed in spec['seeds']:
            plan,checksum = plans(training,manifest['base'],seed)
            with np.load(plan_file(run,subject,seed)) as saved:
                for k,v in plan.items():
                    np.testing.assert_array_equal(saved[k],v)
            for model,rule,head,repeat,p in predictions(run,manifest,subject,seed,train,valid):
                assert np.isfinite(p).all()
                tag = dict(subject=subject,seed=seed,model=model,rule=rule,head=head,repeat=repeat)
                if '_magnitude_' in head:
                    for group,at in groups(valid,straight):
                        err = p[at]-abs(valid['y'][at])
                        tables['amplitude_ridge'].append(dict(**tag,group=group,n=len(err),rmse=rms(err),
                                                            mae=mean(abs(err)),negative=mean(p[at]<0)))
                    continue
                primary = head in ('orig','H-S','H-M') or head.endswith('_d64_a1')
                for group,at in groups(valid,straight):
                    if not primary and group not in ('slow','slow_low','high'):
                        continue
                    row = metrics(valid,p,group,at)
                    if group in SPEEDS and primary:
                        row.update(event_metrics(valid,p,at,events[group]))
                    tables['metrics_'+model[0]].append(dict(**tag,group=group,**row))
                if primary:
                    for group,indices in pairs.items():
                        tables['local'].append(dict(**tag,group=group,**local(valid,p,indices)))
                    for b in range(10):
                        at = (bins==b)&(valid['speed_bin']>0)
                        tables['calibration'].append(dict(**tag,group=str(b),n=int(at.sum()),
                            lower=boundaries[b-1] if b else 0,upper=boundaries[b] if b<9 else NAN,
                            actual=mean(abs(valid['y'][at])),predicted=mean(abs(p[at]))))
        print(subject,'paired windows', {k:len(v) for k,v in pairs.items()},flush=True)
    assert sum(r['n'] for r in tables['local'] if r['model']=='D0' and r['rule']=='slow'
               and r['seed']==0 and r['group']=='low')==1714
    return tables


def average(rows,by):
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row[k] for k in by)].append(row)
    result = []
    for key,items in buckets.items():
        summary = dict(zip(by,key))
        for field in set().union(*items)-set(by)-{'repeat','seed'}:
            values = [r[field] for r in items if field in r and np.isfinite(r[field])]
            summary[field] = mean(values)
        result.append(summary)
    return result


def save(folder,name,rows):
    window.td.csv_table(folder/(name+'.csv'),[
        {k:'NA' if isinstance(v,(float,np.floating)) and not np.isfinite(v) else v for k,v in row.items()}
        for row in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--stage1',type=Path,default=ROOT/'outputs/ULTra-MoCap/cross_speed_representation_diagnosis_stage1/stage1_v1_20261216_215650')
    args = parser.parse_args()
    run = args.run.resolve()
    status = read_json(run/'run_status.json')
    if status['state']!='completed' or status['failures']:
        raise ValueError('Review incomplete or failed runs before evaluation')
    tables = evaluate(run,args.stage1)
    folder = new_run(run/'evaluation','paired_v1')
    print(folder,flush=True)
    for name,rows in tables.items():
        if name!='audit':
            identifiers = ['model','rule','head','group','subject']
            averaged = average(rows,identifiers+['seed'])
            save(folder,name+'_subject',average(averaged,identifiers))
        save(folder,name,rows)
    write_json(folder/'manifest.json',dict(run_sha256=sha256(run/'manifest.json'),code_sha256=sha256(Path(__file__)),
        previous_sha256=sha256(args.stage1/'manifest.json'),counts={k:len(v) for k,v in tables.items()}))


if __name__=='__main__':
    main()
