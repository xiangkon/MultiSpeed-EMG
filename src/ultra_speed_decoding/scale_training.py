"""Frozen stage III models, target transforms and optimization."""
from .scale_data import (M, BASE, OLD, PEOPLE, Q, SPEC, SPEEDS, window, read_json,
                         plan_file, atomic_json, sha256, keys, rms)
import os
import time
from datetime import datetime
import numpy as np
import torch
from torch import nn
from .mapping_models import build
from .moe import state_hash
from .mapping_stage2 import setup


class Attention(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.first = nn.LSTM(width,250,batch_first=True,bidirectional=True)
        self.second = nn.LSTM(500,250,batch_first=True,bidirectional=True)
        self.drop = nn.Dropout(.4)
        self.project = nn.Linear(500,128)
        self.vector = nn.Parameter(nn.init.xavier_uniform_(torch.empty(1,128)))
        self.head = nn.Linear(500,1)

    def forward(self,x):
        a,_ = self.first(x)
        b,_ = self.second(self.drop(a))
        b = self.drop(b)
        weights = (self.project(b).tanh() @ self.vector.T).softmax(1)
        return self.head((weights*b).sum(1))*Q


class TCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.start = nn.Conv1d(6,80,1)
        self.blocks = nn.ModuleList()
        for d in (1,2,4):
            layers = []
            for _ in range(2):
                layers.extend([nn.ConstantPad1d((2*d,0),0),nn.Conv1d(80,80,3,dilation=d),nn.ReLU(),nn.Dropout(.2)])
            self.blocks.append(nn.Sequential(*layers))
        self.head = nn.Sequential(nn.Linear(80,32),nn.ReLU(),nn.Dropout(.2),nn.Linear(32,1))

    def forward(self,x):
        x = self.start(x)
        for block in self.blocks:
            x = (x+block(x)).relu()
        return self.head(x[:,:,-1])*Q


class Joint(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base = base
        self.angle = nn.Sequential(nn.Dropout(.2),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
        base.dropout.register_forward_pre_hook(self.capture)

    def capture(self,module,args):
        self.z = args[0]

    def forward(self,x):
        v = self.base(x)
        return torch.cat((v,self.angle(self.z)),1)


def model_for(name,meta,person,seed):
    torch.manual_seed(seed)
    if name.startswith('M1'):
        model = Attention(2 if name=='M1-DWT' else 6)
    elif name in ('M2','M2+L4'):
        model = TCN()
    else:
        model = build('D2',M['spec'],BASE['network'],meta['scaler'],seed)
        ref = next(r for r in M['E0'] if r['subject']==person and r['seed']==seed)
        assert state_hash(model.state_dict())==ref['initialization_sha256']
        if name=='M3':
            model.output = nn.Linear(32,81)
            model.y_scale.fill_(1)
        elif name=='M4':
            model = Joint(model)
        elif name.startswith('G'):
            model.y_scale.fill_(meta['qt'])
    count = sum(p.numel() for p in model.parameters())
    assert count=={'M1-TD':2084757,'M1-DWT':2076757,'M2':118865,'M2+L4':118865,'M3':118097,'M4':117570}.get(name,115457),count
    return model,count


def twohot(y,nodes):
    y = y.clamp(nodes[0],nodes[-1])
    j = torch.searchsorted(nodes,y).clamp(1,len(nodes)-1)
    t = (y-nodes[j-1])/(nodes[j]-nodes[j-1])
    q = y.new_zeros((len(y),len(nodes)))
    q.scatter_(1,j[:,None],t[:,None])
    q.scatter_(1,(j-1)[:,None],(1-t)[:,None])
    torch.testing.assert_close(q@nodes,y,atol=2e-6,rtol=1e-6)
    return q


def gpu(a):
    return torch.as_tensor(a,dtype=torch.float32,device='cuda')


def inputs(d,name,meta):
    if name=='M1-DWT':
        return gpu(d['dwt'])
    x = gpu(d['x'])
    if name in ('M2','M2+L4','M1-TD'):
        sc = meta['scaler']
        x = (x.flatten(1,2)-gpu(sc['mean'])[:,None])/gpu(sc['scale'])[:,None]
        return x.transpose(1,2).contiguous() if name=='M1-TD' else x
    return x


def run_fit(run,root,name,person,seed,steps):
    setup('cuda')
    folder = root/name/person/f'seed_{seed}'
    folder.mkdir(parents=True)
    start = datetime.now().isoformat()
    info = dict(model=name,subject=person,seed=seed,start=start,pid=os.getpid(),steps=steps)
    atomic_json(folder/'start.json',info)
    print(name,person,seed,start,flush=True)
    directory = run/person
    meta = read_json(directory/'meta.json')
    tr,va = [dict(np.load(directory/(s+'.npz'))) for s in ('train','validation')]
    single = name in ('G-S','G-Sfull')
    fg = name[0] in 'FG'
    angle = name.startswith('G')
    planpath = plan_file(OLD,person,seed)
    key = 'D0' if name=='G-Sfull' else 'D2' if fg else 'E'
    if name.startswith('M4'):
        planpath = directory/f'pairs{seed}.npz'
        key = 'indices'
    with np.load(planpath) as f:
        plan = f[key][:steps]
    sizes = (21+(np.arange(steps)%3==0)) if name=='G-S' else np.full(steps,64)
    draw = torch.as_tensor(plan,dtype=torch.long,device='cuda')
    torch.cuda.reset_peak_memory_stats()
    model,nparams = model_for(name,meta,person,seed)
    info.update(parameters=nparams,initial=state_hash(model.state_dict()),plan=key,plan_sha256=sha256(planpath))
    model.cuda()
    torch.cuda.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(),lr=BASE['training']['learning_rate'])
    x,vx = inputs(tr,name,meta),inputs(va,name,meta)
    center = meta['center'] if angle else 0.
    q = meta['qt'] if angle else Q
    target = 'theta' if angle else 'y'
    y,vy = gpu(tr[target])-center,gpu(va[target])
    theta = (gpu(tr['theta'])-meta['center'])/meta['qt']
    sigma = np.array(meta['sigma'])
    mix2 = rms(sigma)**2
    k = sigma/sigma[0]
    factors = k if angle else 1/k
    def factors_for(d):
        return gpu(np.select([d['trial']==s for s in SPEEDS],factors,default=np.nan))
    f,vf = factors_for(tr),factors_for(va)
    transformed = name in ('F-N','G-N')
    if not transformed:
        vf = torch.ones_like(vf)
    weights = f.square() if name in ('F-W','G-W') else torch.ones_like(y)
    if name in ('L4-Base','M2+L4'):
        b = meta['bounds']
        weights = 1-2*torch.expm1(-(y/b['near_stationary_rad_s']).square())/(1+(y/b['low_upper_rad_s']).square())
    nodes = gpu(meta['nodes'])
    if name=='M3':
        twohot(torch.cat((nodes,(nodes[1:]+nodes[:-1])/2,2*nodes)),nodes)
        soft = twohot(y,nodes)
    valid_sizes = [int((va['trial']==s).sum()) for s in SPEEDS]
    trial = gpu(np.searchsorted(np.cumsum([sum(tr['trial']==s) for s in SPEEDS]),np.arange(len(y)),side='right'))
    indicators = (trial[:,None]==torch.arange(3,device='cuda')).float()
    records,history,traces,diagnostics = {},[],[],[]
    exposure = np.zeros(len(y),int)
    @torch.no_grad()
    def predict():
        model.eval()
        out = torch.cat([model(chunk) for chunk in vx.split(256)])
        p = out.softmax(1)@nodes if name=='M3' else out[:,0]/vf+center
        return p,out

    torch.cuda.synchronize()
    begin = time.perf_counter()
    for step,size in enumerate(sizes,1):
        model.train()
        idx = draw[step-1,:size]
        np.add.at(exposure,plan[step-1,:size],1)
        optimizer.zero_grad(set_to_none=True)
        out = model(x[idx])
        p = out[:,0]
        if transformed:
            p = p/f[idx]
        err = p-y[idx]
        terms = ((out[:,0]-y[idx]*f[idx])/q).square() if transformed else weights[idx]*(err/q).square()
        loss = terms.mean()
        extra = []
        if name in ('L4-Base','M2+L4'):
            loss = terms.sum()/weights[idx].sum()
        elif name=='M3':
            loss = -(soft[idx]*out.log_softmax(1)).sum(1).mean()
        elif name=='M4':
            z = out[:,1]
            residual = (z[1::2]-z[::2])*(meta['qt']/.02)-(p[1::2]+p[::2])/2
            extra = [loss,(z-theta[idx]).square().mean(),residual.square().mean()/mix2]
            if step in SPEC['gradient_checks']:
                row = dict(step=step)
                for term,label in zip(extra,['velocity','angle','kinematic']):
                    grads = torch.autograd.grad(term,tuple(model.parameters()),retain_graph=True,allow_unused=True)
                    row[label] = float(torch.linalg.vector_norm(torch.cat([g.flatten() for g in grads if g is not None])))
                diagnostics.append(row)
            loss = loss+mix2/Q**2*(.25*extra[1]+.1*extra[2])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
        with torch.no_grad():
            trace = [loss,norm,norm*(1/(norm+1e-6)).clamp(max=1),*extra]
            if fg:
                mask = indicators[idx]
                for val in [err.square(),terms]:
                    trace.extend(((mask*val[:,None]).sum(0)/mask.sum(0).clamp(min=1)).unbind())
            traces.append(torch.stack(trace).detach())
        if step%50 and step!=steps:
            continue
        pred,_ = predict()
        scores = torch.stack([part.mean() for part in (pred-vy).square().split(valid_sizes)]).cpu().tolist()
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite validation')
        history.append(dict(step=step,slow_exposure=int(exposure[:sum(tr['trial']=='slow')].sum()),**dict(zip(SPEEDS,scores))))
        criteria = {'slow':scores[0]} if fg else {}
        if not single:
            criteria['equal'] = float(np.mean(scores))
        if step==steps:
            criteria['endpoint'] = next(iter(criteria.values()))
        for rule,score in criteria.items():
            if rule not in records or score<records[rule]['score']:
                records[rule] = dict(step=step,score=score,state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
    seconds = time.perf_counter()-begin
    values = torch.stack(traces).cpu().numpy()
    assert np.isfinite(values).all()
    labels = ['loss','before','after']
    if fg:
        labels.extend([prefix+s for prefix in ('physical_','objective_') for s in SPEEDS])
    if name=='M4':
        labels.extend(['velocity','angle','kinematic'])
        window.td.csv_table(folder/'component_gradients.csv',diagnostics)
    np.savez_compressed(folder/'optimization.npz',exposure=exposure,sizes=sizes,**dict(zip(labels,values.T)))
    window.td.csv_table(folder/'validation_mse.csv',history)
    for rule,r in records.items():
        torch.save(dict(**info,**r,meta=meta),folder/(rule+'.pt'))
        model.load_state_dict(r['state_dict'])
        p,out = predict()
        extra = {}
        if name=='M3':
            extra['entropy'] = -(out.softmax(1)*out.log_softmax(1)).sum(1).cpu().numpy()
        if name=='M4':
            extra['angle'] = (out[:,1]*meta['qt']+meta['center']).cpu().numpy()
        np.savez_compressed(folder/(rule+'.npz'),prediction=p.cpu().numpy(),tick=va['tick'],trial=va['trial'],**extra)
    if fg and steps==5000:
        assert history[-1]['slow_exposure']==(320000 if name=='G-Sfull' else 106667)
    info.update(clip=float((values[:,1]>1).mean()),ms=seconds*1000/steps,peak=torch.cuda.max_memory_allocated()/2**20,
                end=datetime.now().isoformat(),selection={k:r['step'] for k,r in records.items()},
                files={p.name:sha256(p) for p in folder.iterdir()})
    atomic_json(folder/'result.json',info)
    print('done',name,person,seed,round(seconds,2),flush=True)
    return info
