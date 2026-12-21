"""Stage V fixed-budget fits and independent Adam update diagnostics."""
import copy
from itertools import combinations
from time import perf_counter

import numpy as np
import torch
from torch import nn

from src.motion_decoding.models import FeatureCNNLSTM
from . import stage4 as prior
from .raw_sat import RawSAT
from .stage5_data import ARCHIVE, CFG, SPEEDS, check_predictions, read_cache
from .window_common import array_hash


class RawTCN(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.conv = nn.Sequential(nn.Conv1d(2,16,5,padding=2), nn.ReLU(),
                                  nn.Conv1d(16,16,3,padding=1), nn.ReLU())
        self.project = nn.Linear(32,6)

    def forward(self, x):
        encoded = self.conv(x.reshape(-1,20,2).transpose(1,2))
        pooled = torch.cat((encoded.mean(-1), encoded.amax(-1)), 1)
        return self.backbone(self.project(pooled).reshape(-1,20,6).transpose(1,2))


def model_for(name, meta, seed):
    if name=='RawSAT':
        spec = meta['stage5']
        torch.manual_seed(seed)
        return RawSAT(spec['raw_mean'],spec['raw_scale'],prior.Q), 'M2', 118865
    base = 'M2' if name in ('ReplayM2','B6','D3M2M','D3M2S') else 'W200'
    net, count = prior.make(base,meta,{},seed)
    if name=='B5':
        spec = meta['stage5']
        settings = {k:v for k,v in prior.BASE['network'].items() if k!='target_scale_rad_s'}
        torch.manual_seed(seed)
        net = FeatureCNNLSTM(spec['mean'],spec['scale'],[0.],[prior.Q],channels=2,feature_count=8,**settings)
    if name=='B6':
        net = RawTCN(net)
    if name.startswith('C5'):
        net.sequence_length = int(name[2:])//10
    return net, base, count


def input_for(name, d, meta, base):
    if name=='B5':
        return prior.gpu(d['tdplus'])
    if name=='B6':
        return (prior.gpu(d['raw'])-prior.gpu(meta['stage5']['raw_mean']))/prior.gpu(meta['stage5']['raw_scale'])
    if name=='RawSAT':
        return prior.gpu(d['raw'].reshape(-1,RawSAT.samples,2).transpose(0,2,1)).contiguous()
    width = int(name[2:])//10 if name.startswith('C5') else 20
    return prior.tensor(base,dict(x=d['x'][..., -width:]),meta)


def shuffled(x, rng):
    width = x.shape[-1]-20
    order = np.argsort(rng.random((len(x),width)),axis=1)
    idx = torch.as_tensor(order,device=x.device)[:,None,None,:].expand(-1,x.shape[1],x.shape[2],-1)
    return torch.cat((x[..., :width].gather(-1,idx),x[..., -20:]),-1)


def gradient_groups(net):
    groups = {'all':[], 'input':[], 'backbone':[], 'head':[]}
    for i,(name,_) in enumerate(net.named_parameters()):
        layer = name.split('.')[0]
        group = 'input' if layer in ('conv1','start') else 'head' if layer in ('hidden','output','head') else 'backbone'
        groups[group].append(i)
        groups['all'].append(i)
    return groups


def diagnose(net, optimizer, x, y, trial, bins, batches, label, gradient_rows, update_rows):
    device = x.device
    with torch.random.fork_rng(devices=[device.index or 0]):
        clone = copy.deepcopy(net)
        for module in clone.modules():
            if isinstance(module,nn.LSTM):
                module.flatten_parameters()
        params = tuple(clone.parameters())
        main = torch.optim.Adam(params,lr=CFG['learning_rate'])
        saved = copy.deepcopy(optimizer.state_dict())
        groups = gradient_groups(clone)
        for batch, idx in enumerate(batches):
            xb, truth = x[idx], y[idx]
            clone.train()
            e = ((clone(xb)[:,0]-truth)/prior.Q).square()
            masks = {speed:trial[idx]==i for i,speed in enumerate(SPEEDS)}
            masks.update({name:bins[idx]==i for i,name in enumerate(('stationary','low','medium','high'))})
            grads = {name:torch.autograd.grad(e[mask].mean(),params,retain_graph=True)
                     for name,mask in masks.items() if bool(mask.any())}
            actual = torch.autograd.grad(e.mean(),params)
            sizes = {name:int(mask.sum()) for name,mask in masks.items()}
            combined = tuple(sum(grads[s][i]*(sizes[s]/64) for s in SPEEDS) for i in range(len(params)))
            full_grad = torch.cat([v.flatten() for v in actual])
            discrepancy = torch.cat([(a-b).flatten() for a,b in zip(actual,combined)])
            relative_error = float(discrepancy.norm()/full_grad.norm().clamp_min(1e-10))
            assert relative_error<.002,(label,batch,relative_error)
            tag = dict(**label,batch=batch,group_start=int(idx[0]),gradient_relative_error=relative_error,
                       gradient_max_abs_error=float(discrepancy.abs().max()))
            base_grad = {}
            for group, indices in groups.items():
                vectors = {name:torch.cat([g[i].flatten() for i in indices]) for name,g in {**grads,'mixed':actual}.items()}
                norms = {name:float(g.norm()) for name,g in vectors.items()}
                base_grad[group] = vectors
                weighted = sum(sizes[s]*norms[s] for s in SPEEDS)
                for s,t in [*combinations(SPEEDS,2), *[(n,'mixed') for n in masks]]:
                    dot = float(vectors[s]@vectors[t]) if s in vectors and t in vectors else np.nan
                    norm_s,norm_t = norms.get(s,np.nan),norms.get(t,np.nan)
                    gradient_rows.append(dict(**tag,parameter_group=group,first=s,second=t,n_first=sizes[s],
                        n_second=sizes.get(t,64),norm_first=norm_s,norm_second=norm_t,
                        norm_ratio=norm_s/norm_t if norm_t else np.nan,dot=dot,
                        cosine=dot/(norm_s*norm_t) if norm_s and norm_t else np.nan,
                        weighted_share=sizes[s]*norm_s/weighted if s in SPEEDS and weighted else np.nan))
            clone.eval()
            with torch.no_grad():
                old_loss = (clone(xb)[:,0]-truth).square()
                initial = tuple(p.detach().clone() for p in params)
            for clip in (1.,5.,None):
                main.load_state_dict(copy.deepcopy(saved))
                for p,g in zip(params,actual):
                    p.grad = g.detach().clone()
                if clip is not None:
                    nn.utils.clip_grad_norm_(params,clip)
                main.step()
                with torch.no_grad():
                    new_loss = (clone(xb)[:,0]-truth).square()
                    delta = tuple(p.detach()-p0 for p,p0 in zip(params,initial))
                    for group, indices in groups.items():
                        step = torch.cat([delta[i].flatten() for i in indices])
                        for name, mask in masks.items():
                            gradient = base_grad[group].get(name)
                            update_rows.append(dict(**tag,clip='none' if clip is None else int(clip),
                                parameter_group=group,speed_group=name,n=sizes[name],delta_norm=float(step.norm()),
                                descent=float(-(step@gradient)) if gradient is not None else np.nan,
                                physical_mse_before=float(old_loss[mask].mean()),
                                physical_mse_after=float(new_loss[mask].mean())))
                    for p,p0 in zip(params,initial):
                        p.copy_(p0)


def fit(run, cache, name, person, seed, *, steps=5000, m2_clip=None):
    prior.setup('cuda')
    folder = run/'fits'/name/person/f'seed_{seed}'
    folder.mkdir(parents=True)
    start = prior.stamp()
    meta, train, valid = read_cache(cache,person)
    plan = np.load(run/'plans'/person/f'{seed}.npy')
    nslow = int(sum(train['trial']=='slow'))
    single = name in ('D1S','D2S','D3M2S')
    clip = {'D1M':5., 'D1S':5., 'D2M':None, 'D2S':None, 'D3M2M':m2_clip,'D3M2S':m2_clip}.get(name,1.)
    sizes = (plan[:steps]<nslow).sum(1) if single else np.full(steps,64)
    exposure = np.bincount(plan[:steps][np.arange(64)<sizes[:,None]],minlength=len(train['y']))
    if single and steps==5000:
        assert exposure.sum()==106666 and not exposure[nslow:].any()
    net, base, expected = model_for(name,meta,seed)
    count = sum(p.numel() for p in net.parameters())
    init = prior.state_hash(net.state_dict())
    if name!='RawSAT':
        old = prior.completed(ARCHIVE/base/person/f'seed_{seed}')
        if name=='B5':
            assert count/expected<=1.05
        elif name=='B6':
            assert prior.state_hash(net.backbone.state_dict())==old['initial']
        else:
            assert init==old['initial']
    info = dict(model=name,subject=person,seed=seed,start=start,steps=steps,clip_limit=clip,
        parameters=count,extra_parameters=count-expected,initial=init,schedule=array_hash(plan),slow_exposure=int(exposure[:nslow].sum()))
    prior.atomic_json(folder/'start.json',info)
    torch.cuda.reset_peak_memory_stats()
    net.cuda()
    torch.cuda.manual_seed(seed)
    optimizer = torch.optim.Adam(net.parameters(),lr=CFG['learning_rate'])
    x, vx = [input_for(name,d,meta,base) for d in (train,valid)]
    assert x.shape[0]==len(train['y']) and vx.shape[0]==len(valid['y'])
    y, vy = [prior.gpu(d['y']) for d in (train,valid)]
    speed = torch.as_tensor(np.searchsorted(np.cumsum([sum(train['trial']==s) for s in SPEEDS]),np.arange(len(y)),side='right'),device='cuda')
    bins = torch.as_tensor(train['speed_bin'],device='cuda')
    draw = torch.as_tensor(plan,device='cuda',dtype=torch.long)
    valid_counts = [int(sum(valid['trial']==s)) for s in SPEEDS]
    history, best, trace, gradients, updates = [], {}, [], [], []
    order_rng = np.random.default_rng([41217,seed,51])
    check_steps = CFG['diagnostic_steps'] if name.startswith('Replay') else []
    save_all = name in ('D1M','D1S','D2M','D2S','D3M2M','D3M2S')
    diagnostic_state = folder/'diagnostic_state'
    if check_steps or save_all:
        diagnostic_state.mkdir()

    @torch.no_grad()
    def predict():
        net.eval()
        if name.startswith('C5'):
            predictions = []
            for k in range(3):
                data = shuffled(vx,np.random.default_rng([41217,k,52]))
                predictions.append(torch.cat([net(c)[:,0] for c in data.split(256)]))
            return torch.stack(predictions).mean(0)
        return torch.cat([net(c)[:,0] for c in vx.split(256)])

    def checkpoint(step):
        torch.save(dict(step=step,state_dict=net.state_dict(),optimizer=optimizer.state_dict(),
            cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),order_rng=order_rng.bit_generator.state),
            diagnostic_state/f'{step:04}.pt')

    def inspect(step):
        checkpoint(step)
        span = (step+np.arange(CFG['diagnostic_batches']))%len(draw)
        diagnose(net,optimizer,x,y,speed,bins,draw[span],dict(model=base,subject=person,seed=seed,step=step),
                 gradients,updates)

    print('start',name,person,seed,steps,flush=True)
    begin = perf_counter()
    for i,size in enumerate(sizes):
        if i in check_steps:
            inspect(i)
        net.train()
        optimizer.zero_grad(set_to_none=True)
        idx = draw[i,:size]
        batch = x[idx]
        prediction = net(shuffled(batch,order_rng) if name.startswith('C5') else batch)[:,0]
        error = prediction-y[idx]
        terms = (error/prior.Q).square()
        loss = terms.sum()/64
        loss.backward()
        if save_all or steps!=5000:
            if not torch.isfinite(loss):
                raise ValueError(f'nonfinite loss at step {i+1}')
        norm = nn.utils.clip_grad_norm_(net.parameters(),float('inf') if clip is None else clip,
            error_if_nonfinite=save_all or steps!=5000)
        optimizer.step()
        trace.append(torch.stack((loss.detach(),error.detach().square().mean(),norm)))
        step = i+1
        if step%50 and step!=steps:
            continue
        if save_all:
            checkpoint(step)
        pred = predict()
        scores = [float(v.mean()) for v in (pred-vy).square().split(valid_counts)]
        if not all(np.isfinite(scores)) or not bool(torch.isfinite(torch.stack(trace[-50:])).all()):
            raise ValueError(f'nonfinite validation or gradient at/before step {step}')
        history.append(dict(step=step,**dict(zip(SPEEDS,scores))))
        rules = {'slow':scores[0]}
        if not single:
            rules['equal'] = np.mean(scores)
        if step==steps:
            rules['endpoint'] = rules.get('equal',scores[0])
        for rule,score in rules.items():
            if rule not in best or score<best[rule]['score']:
                best[rule] = dict(step=step,score=float(score),state_dict={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},
                                  optimizer=copy.deepcopy(optimizer.state_dict()),cpu_rng=torch.get_rng_state(),
                                  cuda_rng=torch.cuda.get_rng_state(),order_rng=copy.deepcopy(order_rng.bit_generator.state))
    if steps in check_steps:
        inspect(steps)
    elapsed = perf_counter()-begin
    series = torch.stack(trace).cpu().numpy()
    np.savez_compressed(folder/'training.npz',loss=series[:,0],physical=series[:,1],norm=series[:,2],sizes=sizes,exposure=exposure)
    prior.save(folder/'validation.csv',history)
    if gradients:
        prior.save(folder/'gradient.csv',gradients)
        prior.save(folder/'update_projection.csv',updates)
    infer_us = []
    for rule,saved in best.items():
        torch.save(saved,folder/f'{rule}.pt')
        net.load_state_dict(saved['state_dict'])
        t = perf_counter()
        predicted = predict().cpu().numpy()
        infer_us.append(1e6*(perf_counter()-t)/len(predicted))
        np.savez_compressed(folder/f'{rule}.npz',prediction=predicted,tick=valid['tick'],
                            trial=valid['trial'],cycle=valid['cycle_in_split'])
    info.update(end=prior.stamp(),seconds=elapsed,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                inference_us_per_window=float(np.median(infer_us)),physical=float(series[:,1].mean()),
                grad_norm=float(series[:,2].mean()),clip_fraction=float((series[:,2]>clip).mean()) if clip else 0.,
                selection={k:v['step'] for k,v in best.items()})
    if name.startswith('Replay') and steps==5000:
        reference = check_predictions(ARCHIVE/base/person/f'seed_{seed}',valid)
        difference = check_predictions(folder,valid)-reference
        info.update(replay_max_error=float(abs(difference).max()),replay_rmse=float(np.sqrt(np.mean(difference**2))),
                    replay_equal_step=old['selection']['equal'])
        np.testing.assert_allclose(difference,0,rtol=0,atol=1e-5)
    info['files'] = {str(f.relative_to(folder)):prior.sha256(f) for f in folder.rglob('*') if f.is_file()}
    prior.atomic_json(folder/'result.json',info)
    print('done',name,person,seed,round(elapsed,1),flush=True)
    return info
