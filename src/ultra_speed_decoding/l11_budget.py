"""Nested direct rad/s L11 budgets and two equally sampled alternative objectives."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import hashlib
import numpy as np
import torch
from src.gtca_shared_training import ROOT, context, pool, paired_inputs, schedule, array_hash, u, b
from src.gtca_default import DEFAULT_LOSS, combine_relative_rmse

CONFIG = ROOT/'configs/ultra_speed_decoding/l11_budget.json'
SPEC = u.read_json(CONFIG)
SOURCE = ROOT/SPEC['reference']
SINGLE = ROOT/SPEC['singles']
LIMITS = SPEC['limits']
SPEEDS = u.SPEEDS


def objective(code,r):
    if code=='L11':
        return r.amax()
    if code==DEFAULT_LOSS:
        return combine_relative_rmse(r)
    if code=='L14':
        return r.square().mean().sqrt()
    raise ValueError(code)


def extended_schedule(lengths,steps,batch_size,k,prefix):
    if len(lengths)==2 and steps>len(prefix):
        # Drawing both entire speed columns at once would shift the fast prefix.
        tail = schedule(lengths,steps-len(prefix),batch_size,np.random.SeedSequence(k).spawn(1)[0])
        return np.vstack((prefix,tail))
    return schedule(lengths,steps,batch_size,k)


def fit(data,plan,refs,cfg,k,code,limits,*,speeds=SPEEDS,mse_model=None):
    torch.manual_seed(k)
    prefix,digest,mean,scale = plan
    lengths = [len(data['train'][v]['y']) for v in speeds]
    draws = extended_schedule(lengths,max(limits),cfg['batch_size'],k,prefix)
    np.testing.assert_array_equal(draws[:len(prefix)],prefix)
    direct_mse = mse_model is not None
    if direct_mse != (code=='MSE'):
        raise ValueError('MSE requires a model factory')
    net = (mse_model() if direct_mse else b.GTCANet(mean,scale,1.)).cuda()
    params = tuple(net.parameters())
    mlp = direct_mse and cfg['model']=='mlp'
    opt = torch.optim.Adam(params,lr=cfg['mlp_lr' if mlp else 'waveform_lr'],fused=True,capturable=True)
    def gpu(x):
        return torch.as_tensor(x,dtype=torch.float32,device='cuda')
    def tensors(part):
        features,labels = [gpu(np.concatenate([data[part][v][f] for v in speeds]))
                           for f in ('features' if mlp else 'x','y')]
        if direct_mse:
            features = (features-gpu(mean))/gpu(scale)
        return features,labels
    x,y = tensors('train')
    vx,vy = tensors('val')
    counts = [len(data['val'][v]['y']) for v in speeds]
    idxs = torch.as_tensor(draws,device='cuda')
    group = torch.as_tensor(np.repeat(np.arange(len(speeds)),lengths),device='cuda')
    ids = torch.arange(len(speeds),device='cuda')[:,None]
    ref = None if direct_mse else gpu([refs[v]['rmse'] for v in speeds])
    counter = torch.zeros(1,dtype=torch.long,device='cuda')
    total = torch.zeros((),device='cuda')
    diag = torch.zeros((3,len(speeds)),device='cuda')
    clip = cfg['waveform_gradient_clip']
    def update():
        opt.zero_grad(set_to_none=True)
        idx = idxs.index_select(0,counter).squeeze(0)
        err = net(x.index_select(0,idx)).flatten()-y.index_select(0,idx)
        if direct_mse:
            loss = err.square().mean()
        else:
            mask = (group.index_select(0,idx)==ids).to(err.dtype)
            mse = (err.square()*mask).sum(1)/mask.sum(1)
            r = mse.sqrt()/ref
            loss = objective(code,r)
        loss.backward()
        if not mlp:
            norm = torch.nn.utils.clip_grad_norm_(params,clip)
        opt.step()
        counter.add_(1)
        total.add_(loss.detach())
        if direct_mse:
            return
        peak = (r.detach()==r.detach().amax()).float()
        peak = peak/peak.sum()
        diag[0].add_(peak)
        diag[1].add_(peak*norm)
        diag[2].add_(peak*(norm>clip))
    stream,graph = torch.cuda.Stream(),torch.cuda.CUDAGraph()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            update()
    torch.cuda.current_stream().wait_stream(stream)
    opt.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph,stream=stream):
        update()
    history,diagnostics,best,states = [],[],np.inf,{}
    every = cfg['validation_interval']
    for step in range(4,max(limits)+1):
        graph.replay()
        if step%every:
            continue
        net.eval()
        with torch.no_grad():
            pred = net(vx).flatten() if len(speeds)==2 or mlp else torch.cat([net(z).flatten() for z in vx.split(256)])
            row = torch.stack([total/every,*[z.mean() for z in (pred-vy).square().split(counts)]])
            vals = torch.cat((row,diag.flatten())).cpu().numpy()
            start = 1+len(speeds)
            if not np.isfinite(vals).all() or (not direct_mse and abs(vals[start:start+len(speeds)].sum()-every)>1e-4):
                raise ValueError((step,vals))
            total.zero_()
            diag.zero_()
            score = float(vals[1:start].mean(dtype=float))
            history.append([step,float(vals[0]),score,*vals[1:start].tolist()])
            if not direct_mse:
                diagnostics.append(vals[start:].reshape(3,len(speeds)).tolist())
            if score<best:
                best,selected = score,step
                state = {key:z.detach().clone() for key,z in net.state_dict().items()}
            if step in limits:
                if selected not in states:
                    states[selected] = {key:z.cpu() for key,z in state.items()}
        net.train()
    if counter.item()!=max(limits):
        raise ValueError('Incorrect CUDA step count')
    return dict(states=states,history=history,diagnostics=diagnostics,loss=code,seed=k,
                schedule_sha256=array_hash(draws),prefix_sha256=digest)


def train(run,check=False):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    ref,old,_,speeds = context('ultra')
    original = u.read_json(SOURCE/'manifest.json')
    cfg = original['configs']['ultra']
    base = u.read_json(SINGLE/'manifest.json')
    if (cfg['target_scale_rad_s']!=1 or base['config']['target_scale_rad_s']!=1
            or base['subjects']!=cfg['subjects'] or base['dataset_sha256']!=old['identity']['dataset_sha256']):
        raise ValueError('Protocol mismatch')
    paths = [CONFIG,Path(__file__),SOURCE/'manifest.json',SINGLE/'manifest.json',ROOT/'src/gtca_shared_training.py',
             ROOT/'src/gtca_default.py',ROOT/'configs/gtca_default.json']
    for s in cfg['subjects']:
        p = SOURCE/'ultra/reference'/f'{s}.json'
        if u.sha256(p)!=original['sha256'][p.relative_to(ROOT).as_posix()]:
            raise ValueError(p)
        paths.append(p)
    record = dict(spec=SPEC,config=cfg,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
                  hashes={p.relative_to(ROOT).as_posix():u.sha256(p) for p in paths})
    manifest = run/'manifest.json'
    if not check:
        if manifest.exists():
            if u.read_json(manifest)!=record or (run/'summary.csv').exists():
                raise ValueError('Changed or completed study')
        else:
            run.mkdir(parents=True)
            u.write_json(manifest,record)
    start,done = perf_counter(),0
    for s in (cfg['subjects'][:1] if check else cfg['subjects']):
        data = pool('ultra',old,cfg,s,['train','val'])
        refs = u.read_json(SOURCE/'ultra/reference'/f'{s}.json')
        for k in ([0] if check else cfg['seeds']):
            plan = paired_inputs('ultra',ref,s,k,data['train'],speeds,cfg)
            for code,limits in LIMITS.items():
                dest = run/'fits'/s/f'{code}_{k}.pt'
                if not check and dest.exists():
                    continue
                if check:
                    plan = (plan[0][:100],*plan[1:])
                saved = fit(data,plan,refs,cfg,k,code,[100,150,200] if check else limits)
                if check:
                    print(code,saved['history'][1],saved['diagnostics'][0],flush=True)
                    continue
                saved['subject'] = s
                dest.parent.mkdir(exist_ok=True,parents=True)
                with TemporaryDirectory(dir=dest.parent) as t:
                    path = Path(t)/dest.name
                    torch.save(saved,path)
                    path.rename(dest)
                done+=max(limits)
        print(s,done,'new steps',round(perf_counter()-start),'seconds',flush=True)
