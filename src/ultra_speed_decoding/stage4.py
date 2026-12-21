"""Stage IV frozen development and confirmation training."""
import argparse
import csv
import os
import platform
import tempfile
import time
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from .scale_data import (ROOT, OUT, PEOPLE, M, OLD, BASE, Q, SPEEDS, window, read_json,
                         atomic_json, completed, sha256, context, load, combine, keys, plan_file, audit_subject)
from .scale_training import torch, nn, TCN, inputs, state_hash, setup, gpu
from .additional_models import _network
from .mapping_stage2 import exclusive
from .window_common import array_hash
from .training import select_pools

CFG = read_json(ROOT/'configs/ultra_speed_decoding/stage4.json')
SRC = OUT/CFG['source']
JOINT = OUT/CFG['joint']
DEST = OUT.parent/'scale_stage4'
V = CFG['test']
CNN = ('I3','I4','K1','K2','W200','V0','F-N')
L4 = ('K5','K6','M2+L4','V1')
DUAL = ('H2','H3')
save = window.td.csv_table


def stamp():
    return datetime.now().isoformat()


def archived(n,p,s):
    if n in ('W200','V0'):
        ref = next(r for r in M['E0'] if r['subject']==p and r['seed']==s)
        return ROOT/ref['source']
    if n=='V1':
        n='M2+L4'
    return (JOINT if n=='M2+L4' else SRC)/n/p/f'seed_{s}'


def dataset(run,p):
    return SRC/p if p in PEOPLE else run/'V'/p


def schedule(parts,s):
    pools = select_pools(parts,BASE,s)
    batches,h = window.td.schedule(pools,BASE['training'],s)
    offsets = np.cumsum([0]+[len(parts[k]['y']) for k in SPEEDS[:-1]])
    return np.stack([np.concatenate([i+j for i,j in zip(row,offsets)]) for row in batches]),h


def scales(tr,meta):
    c = meta['bounds']['low_upper_rad_s']
    y = tr['y']
    z = np.sign(y)*np.log1p(abs(y)/c)
    mask = [tr['trial']==s for s in SPEEDS]
    sig,sz = [np.sqrt([np.mean(a[m]**2) for m in mask]) for a in (y,z)]
    assert min(sig)>0 and c>0 and np.isfinite(sig).all()
    l = np.log(sig/sig[0])
    return dict(c=float(c),mix2=float(np.mean(sig**2)),slow=float(sig[0]),k=(sig/sig[0]).tolist(),
                sz=float(np.sqrt(np.mean(sz**2))),lo=float(l.min()-np.log(2)),hi=float(l.max()+np.log(2)),mu=float(l.mean()))


def field(d,a):
    return np.select([d['trial']==s for s in SPEEDS],a['k'],default=np.nan)


class Variant(TCN):
    def __init__(self,n,a):
        super().__init__()
        self.n = n
        self.a = a
        if n=='J1':
            for block in self.blocks:
                for j in (0,4):
                    block[j] = nn.ConstantPad1d((2,0),0)
                    block[j+1].dilation = (1,)
        if n in DUAL:
            self.reg = nn.Sequential(nn.Linear(80,32),nn.ReLU(),nn.Dropout(.2),nn.Linear(32,1))
            nn.init.normal_(self.reg[-1].weight,std=CFG['scale_head_sd'])
            nn.init.constant_(self.reg[-1].bias,float(np.log((a['mu']-a['lo'])/(a['hi']-a['mu']))))

    def forward(self,x):
        x = self.start(x)
        for b in self.blocks:
            x = (b(x) if self.n=='J2' else x+b(x)).relu()
        h = x[:,:,-1]
        r = self.head(h)*Q
        if self.n in DUAL:
            logk = self.a['lo']+(self.a['hi']-self.a['lo'])*self.reg(h).sigmoid()
            return torch.cat((r,logk),1)
        return r


def make(n,meta,a,s):
    torch.manual_seed(s)
    if n in CNN:
        sc = meta['scaler']
        net = _network(sc['mean'],sc['scale'],BASE['network'])
    else:
        net = Variant(n,a)
    count = sum(t.numel() for t in net.parameters())
    assert count==(115457 if n in CNN else 121490 if n in DUAL else 118865)
    return net,count


def tensor(n,d,meta):
    return inputs(d,'W200' if n in CNN else 'M2',meta)


def decode(out,n,a,oracle=None):
    raw = out[:,0]
    if n=='H1':
        return raw*oracle
    if n=='H2':
        return raw*out[:,1].exp()
    if n.startswith('I'):
        z = raw/Q*a['sz']
        return a['c']*z.sign()*torch.expm1(z.abs())
    return raw


def sampling(e,nslow,n,s):
    mask = e<nslow
    sizes = mask.sum(1)
    assert set(sizes)=={21,22} and np.array_equal(mask,np.arange(64)<sizes[:,None])
    if n in ('K2','K4','K6'):
        return e,sizes
    if n.startswith('K'):
        full = e.copy()
        full[~mask] = np.random.default_rng([s,406]).integers(nslow,size=(~mask).sum())
        return full,np.full(len(e),64)
    return e,np.full(len(e),64)


def fit(run,root,n,p,s,steps):
    setup('cuda')
    folder = root/n/p/f'seed_{s}'
    folder.mkdir(parents=True)
    info = dict(model=n,subject=p,seed=s,pid=os.getpid(),steps=steps,start=stamp())
    atomic_json(folder/'start.json',info)
    print('start',n,p,s,flush=True)
    data = dataset(run,p)
    meta = read_json(data/'meta.json')
    tr,va = [dict(np.load(data/(part+'.npz'))) for part in ('train','validation')]
    a = scales(tr,meta)
    single = n.startswith('K')
    nslow = int(sum(tr['trial']=='slow'))
    e = np.load(run/'plans'/p/f'{s}.npy')[:steps]
    plan,sizes = sampling(e,nslow,n,s)
    exposure = np.bincount(plan[np.arange(64)<sizes[:,None]],minlength=len(tr['y']))
    if single:
        assert not exposure[nslow:].any()
        if n in ('K2','K4','K6'):
            np.testing.assert_array_equal(exposure[:nslow],np.bincount(e[e<nslow],minlength=nslow))
    torch.cuda.reset_peak_memory_stats()
    net,count = make(n,meta,a,s)
    init = state_hash(net.state_dict())
    shared = state_hash({k:v for k,v in net.state_dict().items() if not k.startswith('reg.')})
    if p in PEOPLE and s<2:
        old = completed(archived('W200' if n in CNN else 'M2',p,s))
        assert shared==(old['fit']['initialization_sha256'] if n in CNN else old['initial'])
    info.update(parameters=count,initial=init,shared=shared,schedule=array_hash(e),draw=array_hash(plan,sizes),
                slow_exposures=int(exposure[:nslow].sum()))
    net.cuda()
    torch.cuda.manual_seed(s)
    opt = torch.optim.Adam(net.parameters(),lr=BASE['training']['learning_rate'])
    x = tensor(n,{'x':tr['x'][:nslow]} if single else tr,meta)
    vx = tensor(n,va,meta)
    y,vy = gpu(tr['y']),gpu(va['y'])
    k = gpu(field(tr,a))
    vk = gpu(field(va,a)) if n=='H1' else None
    z = y.sign()*torch.log1p(y.abs()/a['c'])
    batches = torch.as_tensor(plan,device='cuda',dtype=torch.long)
    if n in L4:
        w = 1-2*torch.expm1(-(y/meta['bounds']['near_stationary_rad_s']).square())/(1+(y/a['c']).square())
        denominators = w[batches].sum(1)
    else:
        denominators = y.new_full((steps,),64)
    valid_counts = [int(sum(va['trial']==t)) for t in SPEEDS]
    history,records,trace = [],{},[]
    @torch.no_grad()
    def predict():
        net.eval()
        out = torch.cat([net(chunk) for chunk in vx.split(256)])
        return decode(out,n,a,vk),out

    torch.cuda.synchronize()
    start = time.perf_counter()
    for i,size in enumerate(sizes):
        net.train()
        opt.zero_grad(set_to_none=True)
        idx = batches[i,:size]
        out = net(x[idx])
        pred = decode(out,n,a,k[idx] if n=='H1' else None)
        truth = y[idx]
        error = pred-truth
        mse = error.square().mean()
        aux = []
        if n=='H1':
            loss = ((out[:,0]-truth/k[idx])/Q).square().mean()
        elif n in DUAL:
            lk = (out[:,1]-k[idx].log()).square().mean()
            lr = ((out[:,0]-truth/k[idx])/a['slow']).square().mean() if n=='H2' else y.new_zeros(())
            loss = a['mix2']/Q**2*(mse/a['mix2']+CFG['lambda_r']*lr+CFG['lambda_k']*lk)
            aux = [lr,lk]
        elif n.startswith('I'):
            lz = ((out[:,0]/Q*a['sz']-z[idx])/a['sz']).square().mean()
            loss = a['mix2']/Q**2*(lz if n in ('I1','I3') else mse/a['mix2']+CFG['hybrid']*lz)
            aux = [lz]
        elif n in L4:
            loss = (w[idx]*(error/Q).square()).sum()/denominators[i]
        else:
            loss = (error/Q).square().sum()/64
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        trace.append(torch.stack([loss,mse,norm,norm*(1/(norm+1e-6)).clamp(max=1),*aux]).detach())
        step = i+1
        if step%50 and step!=steps:
            continue
        pred,_ = predict()
        scores = torch.stack([v.mean() for v in (pred-vy).square().split(valid_counts)]).cpu().tolist()
        if not np.isfinite(scores).all() or not torch.isfinite(torch.stack(trace[-50:])).all():
            raise ValueError((info,step,'nonfinite'))
        history.append(dict(step=step,**dict(zip(SPEEDS,scores))))
        rules = dict(slow=scores[0])
        if not single:
            rules['equal'] = float(np.mean(scores))
        if step==steps:
            rules['endpoint'] = rules.get('equal',scores[0])
        for rule,score in rules.items():
            if rule not in records or score<records[rule]['score']:
                records[rule] = dict(step=step,score=score,state_dict={k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
    seconds = time.perf_counter()-start
    torch.save(dict(step=steps,optimizer=opt.state_dict(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()),
               folder/'optimizer_end.pt')
    vals = torch.stack(trace).cpu().numpy()
    labels = ['loss','physical','before','after']+(['lr','lk'] if n in DUAL else ['lz'] if n.startswith('I') else [])
    np.savez_compressed(folder/'training.npz',sizes=sizes,denominator=denominators.cpu().numpy(),exposure=exposure,**dict(zip(labels,vals.T)))
    save(folder/'validation.csv',history)
    for rule,r in records.items():
        torch.save(dict(**r,**info,transform=a,scaler=meta['scaler']),folder/(rule+'.pt'))
        net.load_state_dict(r['state_dict'])
        pred,out = predict()
        np.savez_compressed(folder/(rule+'.npz'),prediction=pred.cpu().numpy(),raw=out.cpu().numpy(),
                            tick=va['tick'],trial=va['trial'],cycle=va['cycle_in_split'])
    info.update(end=stamp(),peak=torch.cuda.max_memory_allocated()/2**20,ms=seconds*1000/steps,
                clip=float((vals[:,2]>1).mean()),selection={k:v['step'] for k,v in records.items()},
                files={v.name:sha256(v) for v in folder.iterdir()})
    atomic_json(folder/'result.json',info)
    print('done',n,p,s,round(seconds,1),flush=True)


def prepare(run):
    ctx = context(M['spec'])
    data = read_json(ctx[1]['dataset_manifest'])
    assert list(data['scope'])==V['subjects']
    assert read_json(ROOT/'configs/ultra_speed_decoding/study_cnn_lstm.json')['seeds']==V['seeds']==BASE['training']['seeds']
    assert Q==np.deg2rad(100)
    audit = read_json(SRC/'audit.json')
    for file,h in audit['files'].items():
        assert sha256(SRC/file)==h
    check = gpu([-10.,-1.,0.,1.,10.])
    torch.testing.assert_close(decode((check.sign()*torch.log1p(check.abs()/2)*Q)[:,None],'I1',dict(c=2,sz=1)),check)
    rows,reuse = [],[]
    for p in PEOPLE:
        tr,va,sc = load(ctx,p)
        rows.extend(audit_subject(ctx,p,tr,va,sc))
        assert sc==read_json(SRC/p/'meta.json')['scaler']
        for split,parts in [('train',tr),('validation',va)]:
            with np.load(SRC/p/(split+'.npz')) as d:
                for k,v in combine(parts).items():
                    np.testing.assert_array_equal(d[k],v)
        (run/'plans'/p).mkdir(parents=True)
        for s in V['seeds']:
            e,bh = schedule(tr,s)
            np.save(run/'plans'/p/f'{s}.npy',e)
            if s>1:
                continue
            np.testing.assert_array_equal(e,np.load(plan_file(OLD,p,s))['E'])
            for n in ['W200','M2','M2+L4','L4-Base','F-N']:
                path = archived(n,p,s)
                record = completed(path)
                cnn = n=='W200'
                if cnn:
                    record = record['fit']
                    assert record['batch_sha256']==bh and record['completed_updates']==5000
                else:
                    assert record['plan']==('D2' if n=='F-N' else 'E') and record['steps']==5000
                    assert record['plan_sha256']==sha256(plan_file(OLD,p,s))
                with (path/('selection_history.csv' if cnn else 'validation_mse.csv')).open(encoding='utf-8-sig') as f:
                    hist = list(csv.DictReader(f))
                assert [int(r['step']) for r in hist]==list(range(50,5001,50))
                best = min(hist,key=lambda r:np.mean([float(r['validation_'+t+'_mse' if cnn else t]) for t in SPEEDS]))
                assert int(best['step'])==(record['selected_step'] if cnn else record['selection']['equal'])
                ck = path/('model.pt' if cnn else 'equal.pt')
                state = torch.load(ck,map_location='cpu',weights_only=True)
                meta = read_json(SRC/p/'meta.json')
                model,_ = make('W200' if n in ('W200','F-N','L4-Base') else 'M2',meta,{},s)
                assert state_hash(model.state_dict())==record['initialization_sha256' if cnn else 'initial']
                model.load_state_dict(state['state_dict'])
                valid = combine(va)
                x = tensor('W200' if n in ('W200','F-N','L4-Base') else 'M2',valid,meta)
                model.cuda().eval()
                with torch.no_grad():
                    chunks = x.split([len(va[t]['y']) for t in SPEEDS]) if cnn else [x]
                    pred = torch.cat([model(b) for part in chunks for b in part.split(256)])[:,0]
                    if n=='F-N':
                        pred /= gpu(1/field(valid,scales(combine(tr),meta)))
                with np.load(path/('validation_predictions.npz' if cnn else 'equal.npz')) as z:
                    np.testing.assert_array_equal(z['ik_tick' if cnn else 'tick'],valid['tick'])
                    np.testing.assert_array_equal(z['trial_speed' if cnn else 'trial'],valid['trial'])
                    diff = float(max(abs(pred.cpu().numpy()-z['predicted_rad_s' if cnn else 'prediction'])))
                    assert diff<1e-5,(n,p,s,diff)
                reuse.append(dict(subject=p,seed=s,model=n,checkpoint=sha256(ck),step=best['step'],max_diff=diff,slow=int((e<len(tr['slow']['y'])).sum())))
    v = [r for r in rows if r['split']=='validation']
    assert sum(r['windows'] for r in rows if r['split']=='train')==19265
    assert [sum(r[k] for r in v) for k in ('windows','bin0','bin1','bin2','bin3','within','pairs')]==[5538,551,1566,1633,1788,1285,1302]
    assert sum(r['bin1'] for r in v if r['trial']=='slow')==597
    save(run/'development_keys.csv',rows)
    save(run/'reuse.csv',reuse)
    print('verified',len(reuse),'references',set(r['slow'] for r in reuse),flush=True)


def launch(run,root,jobs,steps):
    with ProcessPoolExecutor(max_workers=CFG['parallel']) as pool:
        tasks = [pool.submit(fit,run,root,n,p,s,steps) for n,p,s in jobs if not completed(root/n/p/f'seed_{s}')]
        for task in tasks:
            task.result()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--confirm')
    args = parser.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    with exclusive(DEST):
        if args.confirm:
            from .stage4_confirm import train_confirm
            train_confirm(DEST/args.confirm)
            return
        run = DEST/datetime.now().strftime('sdr_v1_%Y%m%d_%H%M%S')
        print(run,flush=True)
        setup('cuda')
        with tempfile.TemporaryDirectory() as tmp:
            prepare(Path(tmp))
            names = CFG['development']+CFG['replay']
            launch(Path(tmp),Path(tmp),[(n,'P03',0) for n in names],3)
            run.mkdir()
            for f in ['development_keys.csv','reuse.csv','plans']:
                import shutil
                shutil.copytree(Path(tmp)/f,run/f) if f=='plans' else shutil.copy2(Path(tmp)/f,run/f)
        atomic_json(run/'manifest.json',dict(config=CFG,base=BASE,development=PEOPLE,seeds=[0,1],start=stamp(),
            torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),python=platform.python_version(),
            source=sha256(SRC/'audit.json'),code={f.name:sha256(f) for f in [Path(__file__),Path(__file__).with_name('scale_training.py')]}))
        launch(run,run,[(n,p,s) for n in names for s in (0,1) for p in PEOPLE],5000)


if __name__=='__main__':
    main()
