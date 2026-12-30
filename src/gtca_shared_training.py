"""GTCA L7-L12 with paired sampling, validation and full-model gradient balancing."""
import hashlib
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
import numpy as np
import torch
from src.gtca_crossfit import ROOT, SPEC, context, b, u
from src.k2muse_speed_decoding.training import schedule, scaler
from src.ultra_speed_decoding.raw_sat_study import load_trial_inputs, waveform, raw_scaler, array_hash


def pool(name,old,cfg,s,parts):
    if name=='bham':
        return b.load(s,cfg,parts)[0]
    path = Path(old['dataset_manifest'])
    ds = u.read_json(path)
    result = {k:{} for k in parts}
    splits = ['validation' if k=='val' else k for k in parts]
    for v in u.SPEEDS:
        trial = load_trial_inputs(path,ds,s,v,splits)
        for k,z in zip(parts,splits):
            # Match the archived NPZ cache's contiguous layout for float32 reductions.
            raw = np.ascontiguousarray(trial[z]['Raw'],dtype='f')
            result[k][v] = dict(x=waveform(raw),raw=raw,y=trial[z]['y'],time=trial[z]['time'])
    return result


def mixed_reference(name,ref,s,k):
    if name=='bham':
        return b.checkpoint(ref,(s,'gtca','mixed',k))
    return ref/'L3/fits'/s/'mixed'/f'seed_{k}'/'equal.pt'


def paired_inputs(name,ref,s,k,train,speeds,cfg):
    lengths = [len(train[v]['y']) for v in speeds]
    draws = schedule(lengths,cfg['updates'],cfg['batch_size'],k)
    path = mixed_reference(name,ref,s,k)
    prior = torch.load(path,weights_only=True,map_location='cpu')
    if name=='bham':
        mean,scale = scaler(train,speeds,'x')
        digest = hashlib.sha256(draws.tobytes()).hexdigest()
        metadata = prior
        check = [prior['mean'],prior['scale']]
    else:
        raw = {v:dict(x=train[v]['raw']) for v in speeds}
        mean,scale = raw_scaler(raw,{v:np.arange(len(train[v]['y'])) for v in speeds},1e-20)
        digest = array_hash(draws)
        metadata = u.read_json(path.with_name('result.json'))
        check = [prior['emg_mean'],prior['emg_scale']]
    if digest!=metadata['schedule_sha256'] or metadata['seed']!=k:
        raise ValueError(('schedule',s,k))
    for x,y in zip((mean,scale),check):
        np.testing.assert_array_equal(x.astype('f').ravel(),y.numpy().ravel())
    return draws,digest,mean.ravel(),scale.ravel()


def objective(code,mse,rms,reference):
    """All inputs in units of q (q squared for mse)."""
    if code=='L7':
        return (mse.sqrt()/rms.sqrt()).mean()
    if code=='L8':
        cv = rms.std(correction=0)/rms.mean()
        return (mse.sqrt()/rms.pow(cv/(1+cv))).mean()
    if code=='L9':
        return (mse.sqrt()/reference).mean()
    if code=='L10':
        return (mse/reference.square()).mean()
    if code=='L11':
        return (mse.sqrt()/reference).amax()
    raise ValueError(code)


def balance(losses,params):
    """Form the exact stopped-weight gradient without another backward pass."""
    vectors = []
    for i,item in enumerate(losses.unbind()):
        grads = torch.autograd.grad(item,params,retain_graph=i+1<len(losses))
        vectors.append(torch.cat([g.reshape(-1) for g in grads]))
    matrix = torch.stack(vectors)
    norms = torch.linalg.vector_norm(matrix,dim=1)
    # Scale inverse norms by the smallest positive norm to avoid overflow.
    valid = norms>0
    smallest = torch.where(valid,norms,torch.inf).amin()
    inv = torch.where(valid,smallest/norms,0.)
    weights = inv/inv.sum().clamp_min(1.)
    grad = (matrix*weights[:,None]).sum(0)
    for p,g in zip(params,grad.split([p.numel() for p in params])):
        p.grad = g.view_as(p)
    return (losses.detach()*weights).sum(),weights,norms


def fit(name,s,code,k,data,cfg,speeds,paired,refs,*,factory=None,direct=False,mixed_loss=None,
        mlp=False):
    torch.manual_seed(k)
    draws,digest,mean,scale = paired
    q = cfg['target_scale_rad_s']
    if mixed_loss is not None and not direct:
        raise ValueError('Custom loss requires direct prediction')
    if direct and (q!=1. or (code!='L11' and mixed_loss is None)):
        raise ValueError('Direct L11 requires an unscaled output')
    net = (factory or b.GTCANet)(mean,scale,q if name=='ultra' else 1.).cuda()
    params = tuple(net.parameters())
    if factory is None:
        assert sum(p.numel() for p in params)==62341
    optimizer = torch.optim.Adam(params,lr=cfg['mlp_lr' if mlp else 'waveform_lr'],capturable=True,fused=True)
    def tensor(x):
        return torch.as_tensor(x,dtype=torch.float32,device='cuda')
    def batch(part):
        x, y = [tensor(np.concatenate([data[part][v][field] for v in speeds]))
                for field in ('features' if mlp else 'x', 'y')]
        return ((x-tensor(mean))/tensor(scale) if mlp else x), y
    x,y = batch('train')
    vx,vy = batch('val')
    counts = [len(data['val'][v]['y']) for v in speeds]
    sizes = [len(data['train'][v]['y']) for v in speeds]
    group = torch.as_tensor(np.repeat(np.arange(len(speeds)),sizes),device='cuda')
    groups = torch.arange(len(speeds),device='cuda')[:,None]
    scales = [float(np.sqrt(np.mean(data['train'][v]['y']**2))) for v in speeds]
    rms = None if direct else tensor(scales)/q
    reference = tensor([refs[v]['rmse'] for v in speeds]) if mixed_loss is not None or code in ('L9','L10','L11') else None
    if reference is not None and not direct:
        reference = reference/q
    indices = torch.as_tensor(draws,device='cuda')
    counter = torch.zeros(1,device='cuda',dtype=torch.long)
    total = torch.zeros((),device='cuda')
    def update():
        optimizer.zero_grad(set_to_none=True)
        idx = indices.index_select(0,counter).squeeze(0)
        pred = net(x.index_select(0,idx)).flatten()
        actual = y.index_select(0,idx)
        if direct:
            err = pred-actual
        else:
            err = (pred-actual)/q if name=='ultra' else pred-actual/q
        mask = (group.index_select(0,idx)==groups).to(err.dtype)
        mse = (err.square()*mask).sum(1)/mask.sum(1)
        if code=='L12':
            value,_,_ = balance(mse.clamp_min(torch.finfo(mse.dtype).tiny).sqrt(),params)
        else:
            value = objective(code,mse,rms,reference) if mixed_loss is None else mixed_loss(code,mse,reference,err)
            value.backward()
        if not mlp:
            torch.nn.utils.clip_grad_norm_(params,cfg['waveform_gradient_clip'])
        optimizer.step()
        total.add_(value.detach())
        counter.add_(1)
    graph,stream = torch.cuda.CUDAGraph(),torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            update()
    torch.cuda.current_stream().wait_stream(stream)
    optimizer.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph,stream=stream):
        update()
    every = cfg['validation_interval']
    history,best = [],np.inf
    for i in range(4,cfg['updates']+1):
        graph.replay()
        if i%every:
            continue
        net.eval()
        with torch.no_grad():
            if name=='ultra':
                pred = torch.cat([net(z).flatten() for z in vx.split(256)])
            else:
                pred = net(vx).flatten()
                if not direct:
                    pred = pred*q
            values = torch.stack([total/every,*[z.mean() for z in (pred-vy).square().split(counts)]]).cpu().numpy()
            total.zero_()
            if not np.isfinite(values).all():
                raise ValueError((s,k,code,i))
            score = float(values[1:].mean(dtype=float))
            history.append([i,float(values[0]),score,*values[1:].tolist()])
            if score<best:
                best,step = score,i
                state = {key:z.detach().clone() for key,z in net.state_dict().items()}
        net.train()
    if counter.item()!=cfg['updates']:
        raise ValueError('Incorrect update count')
    return dict(subject=s,seed=k,loss=code,steps=counter.item(),schedule_sha256=digest,
                selected_step=step,validation_mse=best,history=history,training_rms=scales,
                state_dict={key:z.cpu() for key,z in state.items()},output_factor=1. if name=='ultra' else q)


def train(name,run,check=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(name=='ultra')
    ref,old,cfg,speeds = context(name)
    people = cfg['subjects'][:1] if check else cfg['subjects']
    seeds = [0] if check else cfg['seeds']
    if not check:
        files = [Path(__file__),ROOT/'src/gtca_crossfit.py',ROOT/'scripts/gtca_shared_losses.py',
                 ref/'manifest.json',run/'reference/calibration.json']
        for s in people:
            files.append(run/'reference'/f'{s}.json')
            for k in seeds:
                path = mixed_reference(name,ref,s,k)
                files.append(path)
                if name=='ultra':
                    files.append(path.with_name('result.json'))
        record = dict(spec=SPEC,config=cfg,torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                      sha256={p.relative_to(ROOT).as_posix():u.sha256(p) for p in files})
        dest = run/'manifest.json'
        if dest.exists():
            if record!=u.read_json(dest) or (run/'summary.csv').exists():
                raise ValueError('Changed or evaluated study')
        else:
            u.write_json(dest,record)
    planned = len(people)*len(seeds)*len(SPEC['codes'])
    start,n,fresh = perf_counter(),0,0
    for s in people:
        data = pool(name,old,cfg,s,['train','val'])
        refs = ({v:dict(rmse=1.) for v in speeds} if check else u.read_json(run/'reference'/f'{s}.json'))
        plans = {k:paired_inputs(name,ref,s,k,data['train'],speeds,cfg) for k in seeds}
        for code in SPEC['codes']:
            for k in seeds:
                n+=1
                dest = run/'fits'/s/f'{code}_{k}.pt'
                if not check and dest.exists():
                    continue
                budget = dict(cfg,updates=100) if check else cfg
                result = fit(name,s,code,k,data,budget,speeds,plans[k],refs)
                if check:
                    print(name,code,result['validation_mse'],flush=True)
                    continue
                dest.parent.mkdir(exist_ok=True,parents=True)
                with TemporaryDirectory(dir=dest.parent) as temp:
                    path = Path(temp)/dest.name
                    torch.save(result,path)
                    path.rename(dest)
                fresh+=1
            if fresh:
                eta = (perf_counter()-start)/fresh*(planned-n)/60
                print(name,s,code,n,planned,f'ETA {eta:.1f} min',flush=True)
