"""BHaM GTCA-Net: paired loss study with the first-stage clocks and batches."""
import hashlib
import json
from datetime import datetime
from time import perf_counter

from .study import (OUT, ROOT, CONFIG, checkpoint, load, model, schedule, sha256,
                    split_manifest, verify, SPEEDS)
from src.k2muse_speed_decoding.training import scaler
import numpy as np
import torch


SPEC = CONFIG.with_name('losses.json')


def objective(code, pred, truth, rms, weight, floor):
    """Two contiguous equal-sized speed groups. All arguments use units of velocity/q."""
    e = pred-truth
    if code == 'L1':
        return e.square().mean()
    mse = e.square().mean(1)
    if code == 'L2':
        return mse.sqrt().mean()
    if code == 'L3':
        return (mse/rms.square()).mean()
    base = (mse.sqrt()/rms).mean()
    if code == 'L4':
        return base
    centered = truth-truth.mean(1,keepdim=True)
    variance = centered.square().mean(1)
    lower = floor*rms.square()
    if code == 'L5':
        # Cov(y, prediction-y)/Var(y) is slope minus one.
        penalty = ((centered*e).mean(1)/variance.clamp_min(lower)).square()
    elif code == 'L6':
        # MSE/(Var(y)+Var(p)+(mean(y)-mean(p))^2) equals 1-CCC.
        denom = variance + pred.var(1,correction=0) + e.mean(1).square()
        penalty = mse/denom.clamp_min(lower)
    else:
        raise ValueError(code)
    return base+weight*penalty.mean()


def variants(spec):
    for code in spec['losses']:
        for weight in spec['auxiliary_weights'] if code in ('L5','L6') else [0.]:
            yield code,weight


def target(run, subject, code, weight, seed):
    return run/'fits'/subject/f'{code}_{weight:g}_{seed}.pt'


def restore(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def fit_loss(data, cfg, spec, code, weight, seed, reference, budget=None):
    torch.manual_seed(seed)
    steps = budget or cfg['updates']
    train = data['train']
    q = cfg['target_scale_rad_s']
    draws = schedule([len(train[v]['y']) for v in SPEEDS],cfg['updates'],cfg['batch_size'],seed)
    digest = hashlib.sha256(draws.tobytes()).hexdigest()
    mean,scale = scaler(train,SPEEDS,'x')
    if (digest != reference['schedule_sha256'] or not np.array_equal(reference['mean'].numpy(),mean)
            or not np.array_equal(reference['scale'].numpy(),scale)):
        raise ValueError('Inconsistent first-stage sampling or normalization')
    rms = np.array([np.sqrt(np.mean(train[v]['y']**2)) for v in SPEEDS])
    if not np.all(np.isfinite(rms) & (rms>0)):
        raise ValueError('Invalid training target RMS')
    def gpu(a):
        return torch.as_tensor(a,device='cuda',dtype=torch.float32)
    def tensors(part):
        x,y = [gpu(np.concatenate([data[part][v][k] for v in SPEEDS])) for k in ('x','y')]
        return (x-gpu(mean))/gpu(scale),y
    x,y = tensors('train')
    vx,vy = tensors('val')
    counts = [len(data['val'][v]['y']) for v in SPEEDS]
    norm = gpu(rms/q)
    indices = torch.as_tensor(draws,device='cuda')
    net = model('gtca',cfg['channels']).cuda()
    params = tuple(net.parameters())
    opt = torch.optim.Adam(params,lr=cfg['waveform_lr'],fused=True,capturable=True)
    counter = torch.zeros(1,dtype=torch.long,device='cuda')
    total = torch.zeros((),device='cuda')
    def update():
        opt.zero_grad(set_to_none=True)
        idx = indices.index_select(0,counter).squeeze(0)
        pred = net(x.index_select(0,idx)).reshape(2,-1)
        truth = y.index_select(0,idx).reshape(2,-1)/q
        loss = objective(code,pred,truth,norm,weight,spec['variance_floor_relative'])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,cfg['waveform_gradient_clip'])
        opt.step()
        counter.add_(1)
        total.add_(loss.detach())
    graph,stream = torch.cuda.CUDAGraph(),torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            update()
    torch.cuda.current_stream().wait_stream(stream)
    opt.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph,stream=stream):
        update()
    history,best = [],np.inf
    every = cfg['validation_interval']
    for step in range(4,steps+1):
        graph.replay()
        if step%every:
            continue
        net.eval()
        with torch.no_grad():
            errors = (net(vx).flatten()*q-vy).square()
            vals = torch.stack([total,*(block.mean() for block in errors.split(counts))]).cpu().numpy()
            total.zero_()
            if not np.isfinite(vals).all():
                raise FloatingPointError((code,weight,step))
            score = float(vals[1:].mean(dtype=np.float64))
            history.append([step,float(vals[0])/every,score,*vals[1:].tolist()])
            if score < best:
                best,selected = score,step
                state = {k:v.detach().clone() for k,v in net.state_dict().items()}
        net.train()
    if counter.item()!=steps:
        raise RuntimeError('Step count mismatch')
    return dict(state_dict={k:v.cpu() for k,v in state.items()},mean=torch.from_numpy(mean),
                scale=torch.from_numpy(scale),selected_step=selected,validation_mse=best,
                history=history,model='gtca',channels=cfg['channels'],condition='mixed',seed=seed,
                steps=steps,schedule_sha256=digest,loss=code,weight=weight,training_rms=rms.tolist(),
                target_scale_rad_s=q)


def run_training(resume=None):
    torch.set_num_threads(1)
    spec = json.loads(SPEC.read_text())
    cfg = json.loads(CONFIG.read_text())
    ref = OUT/spec['reference']
    if split_manifest(cfg)!=json.loads((ref/'manifest.json').read_text()):
        raise ValueError('Reference source or split mismatch')
    hashes,files = {},{}
    for s in cfg['subjects']:
        for seed in cfg['seeds']:
            for c in cfg['conditions']:
                key = (s,'gtca',c,seed)
                path = checkpoint(ref,key)
                verify(restore(path),key,cfg,hashes)
                files[path.relative_to(ref).as_posix()] = sha256(path)
    tasks = [(code,w) for code,w in variants(spec) if code!='L2']
    record = dict(spec=spec,config=cfg,reference_manifest=sha256(ref/'manifest.json'),
                  reference_fits=files,training_sha256=sha256(ROOT/'src/bham_speed_decoding/losses.py'))
    run = resume or OUT/(spec['method_version']+'_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    if resume:
        if record!=json.loads((run/'manifest.json').read_text()):
            raise ValueError('Changed protocol')
    else:
        run.mkdir(parents=True)
        (run/'manifest.json').write_text(json.dumps(record,indent=2))
    print(run,flush=True)
    count=fresh=0
    total = len(tasks)*len(cfg['subjects'])*len(cfg['seeds'])
    start = perf_counter()
    for s in cfg['subjects']:
        data,_ = load(s,cfg)
        (run/'fits'/s).mkdir(exist_ok=True,parents=True)
        for code,w in tasks:
            for seed in cfg['seeds']:
                path = target(run,s,code,w,seed)
                count+=1
                if path.exists():
                    continue
                base = restore(checkpoint(ref,(s,'gtca','mixed',seed)))
                result = fit_loss(data,cfg,spec,code,w,seed,base)
                result['subject'] = s
                temp = path.with_suffix('.partial')
                try:
                    torch.save(result,temp)
                    temp.rename(path)
                finally:
                    temp.unlink(missing_ok=True)
                fresh+=1
            if fresh:
                eta = (perf_counter()-start)*(total-count)/fresh/60
                print(f'{datetime.now():%H:%M:%S} {count}/{total} {s} {code} {w:g} ETA {eta:.1f} min',flush=True)
    return run
