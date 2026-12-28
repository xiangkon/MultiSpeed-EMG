"""Train the paired GTCA variants on the frozen BHaM protocol."""
import hashlib
import json
from datetime import datetime
from time import perf_counter

from .losses import (OUT, ROOT, CONFIG, SPEEDS, load, restore, checkpoint, schedule,
                     scaler, sha256, split_manifest, target)
from .adaptive import AdaptiveGTCA, loss
import numpy as np
import torch


SPEC = CONFIG.with_name('adaptive.json')


def cycle_rms(train, cycles, speeds):
    result = []
    for speed in speeds:
        y = train[speed]['y']
        a = np.zeros_like(y)
        for cycle in cycles:
            if cycle['split']!='train' or cycle['speed']!=speed:
                continue
            idx = (train[speed]['time']>=cycle['start']) & (train[speed]['time']<cycle['end'])
            if idx.sum()!=cycle['windows'] or np.any(a[idx]):
                raise ValueError(cycle)
            a[idx] = np.sqrt(np.mean(y[idx]**2))
        if not np.all(np.isfinite(a)&(a>0)):
            raise ValueError('Missing training-cycle amplitude')
        result.append(a)
    return np.concatenate(result)


def baseline(spec,subject,condition,seed):
    if condition=='mixed':
        return target(OUT/spec['second_stage'],subject,spec['mixed_loss'],0.,seed)
    return checkpoint(OUT/spec['first_stage'],(subject,'gtca',condition,seed))


def fit(data,cycles,cfg,spec,key,budget=None):
    subject,kind,condition,seed = key
    torch.manual_seed(seed)
    steps = budget or cfg['updates']
    speeds = SPEEDS if condition=='mixed' else (condition,)
    train = data['train']
    q = cfg['target_scale_rad_s']
    draws = schedule([len(train[v]['y']) for v in speeds],cfg['updates'],cfg['batch_size'],seed)
    digest = hashlib.sha256(draws.tobytes()).hexdigest()
    mean,scale = scaler(train,speeds,'x')
    ref = restore(baseline(spec,subject,condition,seed))
    if (ref['schedule_sha256']!=digest or not np.array_equal(ref['mean'].numpy(),mean)
            or not np.array_equal(ref['scale'].numpy(),scale)):
        raise ValueError(('Changed training pool',key))
    rms = np.array([np.sqrt(np.mean(train[v]['y']**2)) for v in speeds])
    center = float(np.sqrt(np.mean(rms**2)))
    def gpu(a):
        return torch.as_tensor(a,device='cuda',dtype=torch.float32)
    def tensors(part):
        x,y = [gpu(np.concatenate([data[part][v][k] for v in speeds])) for k in ('x','y')]
        return (x-gpu(mean))/gpu(scale),y
    x,y = tensors('train')
    vx,vy = tensors('val')
    counts = [len(data['val'][v]['y']) for v in speeds]
    norm = gpu(rms/q)
    amplitudes = gpu(cycle_rms(train,cycles,speeds)/q) if kind=='decoupled' else None
    indices = torch.as_tensor(draws,device='cuda')
    net = AdaptiveGTCA(kind,spec,q,center).cuda()
    params = tuple(net.parameters())
    opt = torch.optim.Adam(params,lr=cfg['waveform_lr'],fused=True,capturable=True)
    counter = torch.zeros(1,dtype=torch.long,device='cuda')
    total = torch.zeros((),device='cuda')
    def update():
        opt.zero_grad(set_to_none=True)
        idx = indices.index_select(0,counter).squeeze(0)
        parts = net.components(x.index_select(0,idx))
        amp = amplitudes.index_select(0,idx) if amplitudes is not None else None
        objective = loss(parts,y.index_select(0,idx)/q,norm,amp,kind,spec)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(params,cfg['waveform_gradient_clip'])
        opt.step()
        counter.add_(1)
        total.add_(objective.detach())
    graph,stream = torch.cuda.CUDAGraph(),torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            update()
    torch.cuda.current_stream().wait_stream(stream)
    opt.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph,stream=stream):
        update()
    graph.replay()
    history,best = [],np.inf
    every = cfg['validation_interval']
    for step in range(5,steps+1):
        graph.replay()
        if step%every:
            continue
        net.eval()
        with torch.no_grad():
            errors = (net(vx)*q-vy).square()
            vals = torch.stack([total,*(block.mean() for block in errors.split(counts))]).cpu().numpy()
            total.zero_()
            if not np.isfinite(vals).all():
                raise FloatingPointError((key,step))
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
                history=history,model=kind,channels=cfg['channels'],condition=condition,seed=seed,
                steps=steps,schedule_sha256=digest,training_rms=rms.tolist(),subject=subject,
                amplitude_center=center,target_scale_rad_s=q)


def tasks(cfg,spec):
    for s in cfg['subjects']:
        for kind in spec['models']:
            for c in cfg['conditions']:
                for k in cfg['seeds']:
                    yield s,kind,c,k


def fit_path(run,spec,key):
    if 'adaptive_reference' in spec and key[2]!='mixed':
        run = OUT/spec['adaptive_reference']
    return checkpoint(run,key)


def train(resume=None,*,mse=False):
    torch.set_num_threads(1)
    spec,cfg = json.loads(SPEC.read_text()),json.loads(CONFIG.read_text())
    ref = OUT/spec['first_stage']/'manifest.json'
    second = OUT/spec['second_stage']/'manifest.json'
    previous = json.loads(second.read_text())
    if (split_manifest(cfg)!=json.loads(ref.read_text()) or previous['reference_manifest']!=sha256(ref)
            or previous['training_sha256']!=sha256(ROOT/'src/bham_speed_decoding/losses.py')):
        raise ValueError('Reference mismatch')
    keys = list(tasks(cfg,spec))
    files = {baseline(spec,s,c,k) for s,_,c,k in keys}
    if mse:
        override = json.loads(SPEC.with_name('adaptive_mse.json').read_text())
        archive = OUT/override['adaptive_reference']
        old = json.loads((archive/'manifest.json').read_text())
        if old['config']!=cfg or old['spec']!=spec or override['mixed_loss']!='L1':
            raise ValueError('Incompatible adaptive reference')
        spec.update(override)
        files.update([archive/'manifest.json',archive/'metrics.csv'])
        files.update(checkpoint(archive,key) for key in keys)
        for s in cfg['subjects']:
            for stage in ('first_stage','second_stage'):
                files.add(OUT/spec[stage]/'fits'/s/'predictions.npz')
        keys = [key for key in keys if key[2]=='mixed']
        files.update(baseline(spec,s,c,k) for s,_,c,k in keys)
    files.update([ref,second,ROOT/'scripts/bham_adaptive.py',ROOT/'src/bham_speed_decoding/adaptive.py',
                  ROOT/'src/bham_speed_decoding/adaptive_training.py'])
    counts = {m:sum(p.numel() for p in AdaptiveGTCA(m,spec,1.,1.).parameters()) for m in spec['models']}
    record = dict(config=cfg,spec=spec,parameters=counts,sha256={
        p.relative_to(ROOT).as_posix():sha256(p) for p in sorted(files)})
    print(counts,flush=True)
    data,cycles = load(cfg['subjects'][0],cfg)
    for m in spec['models']:
        for c in ('slow','mixed'):
            fit(data,cycles,cfg,spec,(cfg['subjects'][0],m,c,0),budget=100)
    run = resume or OUT/(spec['method_version']+'_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    if resume:
        if json.loads((run/'manifest.json').read_text())!=record:
            raise ValueError('Changed run')
    else:
        run.mkdir(parents=True)
        (run/'manifest.json').write_text(json.dumps(record,indent=2))
    print(run,flush=True)
    started,current,fresh = perf_counter(),None,0
    for i,key in enumerate(keys,1):
        s,kind,c,k = key
        path = checkpoint(run,key)
        if path.exists():
            continue
        if current!=s:
            data,cycles = load(s,cfg)
            path.parent.mkdir(parents=True,exist_ok=True)
            current = s
        saved = fit(data,cycles,cfg,spec,key)
        tmp = path.with_suffix('.partial')
        try:
            torch.save(saved,tmp)
            tmp.rename(path)
        finally:
            tmp.unlink(missing_ok=True)
        fresh+=1
        if fresh==1 or i%5==0:
            eta = (perf_counter()-started)*(len(keys)-i)/fresh/60
            print(f'{datetime.now():%H:%M:%S} {i}/{len(keys)} {s} {kind} {c} ETA {eta:.1f} min',flush=True)
    return run
