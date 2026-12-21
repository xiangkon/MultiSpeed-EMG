"""Freeze development decisions and run the predeclared within-person test once."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from .stage4 import (ROOT, PEOPLE, V, CFG, DEST, SPEEDS, make, tensor, scales, stamp, torch, setup,
                     exclusive, read_json, sha256, atomic_json, completed, save, archived, array_hash, state_hash)
from .stage4_confirm import source, dataset, checkpoint, grid, combine
from .stage4_metrics import masks, measure, aggregate, assess, store_tables

REPORT = ROOT/'docs/report/solution_evaluation/MultiSpeed-EMG_尺度适应回归与全受试者验证_第四阶段实验评估报告.md'


def code():
    return {f:sha256(Path(__file__).with_name(f)) for f in ['stage4.py','stage4_confirm.py','stage4_test.py',
            'stage4_metrics.py','mapping_evaluation.py','moe_evaluation.py','scale_training.py','scale_data.py']}


@torch.no_grad()
def infer(run,p,s,n,d):
    meta = read_json(dataset(run,p)/'meta.json')
    path = checkpoint(run,n,p,s)
    weights = torch.load(path,map_location='cpu',weights_only=True)
    net,count = make(n,meta,{},s)
    assert state_hash(net.state_dict())==weights.get('initialization_sha256',weights.get('initial'))
    net.load_state_dict(weights['state_dict'])
    net.cuda().eval()
    x = tensor(n,d,meta)
    chunks = x.split([int((d['trial']==t).sum()) for t in SPEEDS]) if n=='V0' else [x]
    pred = torch.cat([net(b) for part in chunks for b in part.split(256)])[:,0].cpu().numpy()
    assert pred.shape==d['y'].shape and np.isfinite(pred).all()
    return pred


def verify(run):
    root = run/'V'
    path,data = source()
    protocol = read_json(root/'training_protocol.json')
    assert protocol['dataset']==sha256(path) and protocol['test']==V
    assert read_json(run/'manifest.json')['config']==CFG
    for f,h in protocol['files'].items():
        assert sha256(run/f)==h
    audit = []
    for p in V['subjects']:
        va = dict(np.load(dataset(run,p)/'validation.npz'))
        for s in V['seeds']:
            plan = np.load(run/'plans'/p/f'{s}.npy')
            for n in V['models']:
                ck = checkpoint(run,n,p,s)
                old = p in PEOPLE and s<2
                cnn = old and n=='V0'
                info = completed(ck.parent)
                if not old:
                    assert info['schedule']==array_hash(plan)
                if cnn:
                    info = info['fit']
                    assert info['completed_updates']==5000
                    step = info['selected_step']
                else:
                    assert info['steps']==5000
                    step = info['selection']['equal']
                history = 'selection_history.csv' if cnn else 'validation_mse.csv' if old else 'validation.csv'
                with (ck.parent/history).open(encoding='utf-8-sig') as f:
                    rows = list(csv.DictReader(f))
                assert [int(r['step']) for r in rows]==list(range(50,5001,50))
                assert int(min(rows,key=lambda r:np.mean([float(r['validation_'+t+'_mse' if cnn else t]) for t in SPEEDS]))['step'])==step
                pred = infer(run,p,s,n,va)
                with np.load(ck.parent/('validation_predictions.npz' if cnn else 'equal.npz')) as z:
                    np.testing.assert_array_equal(va['tick'],z['ik_tick' if cnn else 'tick'])
                    np.testing.assert_array_equal(va['trial'],z['trial_speed' if cnn else 'trial'])
                    diff = max(abs(pred-z['predicted_rad_s' if cnn else 'prediction']))
                    # New V0 training exported validation in joint chunks; check the exact saved order as well.
                    if not old and n=='V0':
                        net,_ = make(n,read_json(dataset(run,p)/'meta.json'),{},s)
                        net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['state_dict'])
                        net.cuda().eval()
                        with torch.no_grad():
                            joint = torch.cat([net(b) for b in tensor(n,va,{}).split(256)])[:,0].cpu().numpy()
                        exact = max(abs(joint-z['prediction']))
                    else:
                        exact = diff
                    assert exact<1e-5,(p,s,n,exact)
                audit.append(dict(model=n,subject=p,seed=s,reused=old,step=step,checkpoint=sha256(ck),
                                  plan=array_hash(plan),validation_max_diff=exact,trial_batch_diff=diff))
        print('qualified',p,flush=True)
    assert len(audit)==110 and sum(r['reused'] for r in audit)==24
    return audit


def freeze(run):
    root = run/'V'
    assert not (root/'test_access.json').exists()
    assert not (root/'frozen_protocol.json').exists()
    report = REPORT.read_text(encoding='utf-8')
    assert run.name in report and (run/'evaluation/manifest.json').exists()
    audit = verify(run)
    save(root/'checkpoints.csv',audit)
    atomic_json(root/'frozen_protocol.json',dict(protocol=V,code=code(),time=stamp(),report=sha256(REPORT),
                    validation=sha256(run/'evaluation/manifest.json'),checkpoints=sha256(root/'checkpoints.csv'),
                    inference='V0 trialwise batches of 256, V1 concatenated batches of 256; same keys',
                    example='P02 seed 0 Slow and Fast; complete test segments',units='rad/s'))


def test(run):
    root = run/'V'
    frozen = read_json(root/'frozen_protocol.json')
    assert frozen['protocol']==V and frozen['code']==code() and frozen['report']==sha256(REPORT)
    assert frozen['checkpoints']==sha256(root/'checkpoints.csv')
    assert frozen['validation']==sha256(run/'evaluation/manifest.json')
    with (root/'checkpoints.csv').open(encoding='utf-8-sig') as f:
        refs = {(r['model'],r['subject'],int(r['seed'])):r['checkpoint'] for r in csv.DictReader(f)}
    for (n,p,s),h in refs.items():
        assert sha256(checkpoint(run,n,p,s))==h
    path,data = source()
    assert read_json(root/'training_protocol.json')['dataset']==sha256(path)
    access = root/'test_access.json'
    assert not access.exists()
    folder = root/'test_predictions'
    folder.mkdir()
    log = dict(opened=stamp(),frozen=sha256(root/'frozen_protocol.json'),subjects={})
    atomic_json(access,log)
    for p in V['subjects']:
        parts,_,state,events,rows = grid(path,data,p,'test',root)
        d = combine(parts)
        result = {k:v for k,v in d.items() if k!='x'}
        result.update(angle=state[:,1],acceleration=state[:,2])
        for s in V['seeds']:
            for n in V['models']:
                result[f'{n}_{s}'] = infer(run,p,s,n,d)
        np.savez_compressed(folder/(p+'.npz'),**result)
        save(folder/(p+'_keys.csv'),rows)
        atomic_json(folder/(p+'_events.json'),events)
        log['subjects'][p] = dict(time=stamp(),windows=len(d['y']),files={f.name:sha256(f) for f in folder.glob(p+'*')})
        atomic_json(access,log)
        print('test',p,len(d['y']),flush=True)
    log['closed'] = stamp()
    atomic_json(access,log)


def analyze(run):
    root = run/'V'
    log = read_json(root/'test_access.json')
    assert log['closed'] and sorted(log['subjects'])==V['subjects']
    tables = defaultdict(list)
    for p in V['subjects']:
        folder = root/'test_predictions'
        for f,h in log['subjects'][p]['files'].items():
            assert sha256(folder/f)==h
        d = dict(np.load(folder/(p+'.npz')))
        events = read_json(folder/(p+'_events.json'))
        tr = dict(np.load(dataset(run,p)/'train.npz'))
        limits = read_json(root/p/'meta.json')['local']
        regions = masks(d,tr,d['angle'],d['acceleration'],limits)
        for s in V['seeds']:
            for n in V['models']:
                tag = dict(subject=p,seed=s,model=n,rule='equal')
                measure(tables,tag,d,d[f'{n}_{s}'],regions,events)
    arrays = aggregate(tables,V['subjects'],V['seeds'])
    for cohort in ['all','development','new']:
        ix = [i for i,p in enumerate(V['subjects']) if cohort=='all' or (p in PEOPLE)==(cohort=='development')]
        assess(tables,arrays,V['subjects'],'V1','V0',cohort,np.array(ix),screen=cohort=='all')
    folder = root/'evaluation'
    folder.mkdir()
    store_tables(folder,tables)
    atomic_json(folder/'manifest.json',dict(code=code(),time=stamp(),rows={k:len(v) for k,v in tables.items()},
                access=sha256(root/'test_access.json')))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('action',choices=['freeze','test','analyze'])
    args = parser.parse_args()
    setup('cuda')
    with exclusive(DEST):
        {'freeze':freeze,'test':test,'analyze':analyze}[args.action](DEST/args.run)


if __name__=='__main__':
    main()
