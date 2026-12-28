"""Fixed-budget, speed-balanced K2MUSE training with split-local validation."""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import hashlib
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .inputs import FIVE, build_model

SPEEDS = ('slow', 'normal', 'fast')


def training_speeds(condition):
    if condition not in (*SPEEDS, 'mixed'):
        raise ValueError(condition)
    return SPEEDS if condition == 'mixed' else (condition,)


def schedule(lengths, updates, batch_size, seed):
    """One index plan shared by every model; rotate the extra slot like ULTra."""
    if len(lengths) not in (1, 2, 3) or min(lengths) <= 0 or batch_size < len(lengths):
        raise ValueError('Empty or unbalanced training pools')
    rng = np.random.default_rng(seed)
    if len(lengths) == 1:
        return rng.integers(lengths[0], size=(updates, batch_size))
    if len(lengths) == 2:
        if batch_size % 2:
            raise ValueError('Two-speed batches must be even')
        size = (updates, batch_size // 2)
        return np.hstack((rng.integers(lengths[0], size=size),
                          rng.integers(lengths[0], sum(lengths), size=size)))
    base, extra = divmod(batch_size, 3)
    steps = np.arange(1, updates+1)[:, None]
    counts = base + ((np.arange(3) - steps) % 3 < extra)
    col = np.arange(batch_size)[None, :]
    speed = (col >= counts[:, :1]).astype(int) + (col >= counts[:, :2].sum(1, keepdims=True))
    offsets = np.cumsum([0, *lengths])
    return rng.integers(offsets[speed], offsets[speed+1])


def scaler(train, speeds, field):
    """Each speed contributes equally; raw EMG statistics include the time axis."""
    arrays = [train[s][field].astype(np.float64, copy=False) for s in speeds]
    axes = (0, 2) if field == 'x' else (0,)
    mean = np.mean([a.mean(axis=axes, keepdims=True) for a in arrays], 0)
    var = np.mean([np.square(a-mean).mean(axis=axes, keepdims=True) for a in arrays], 0)
    scale = np.where(var > 1e-20, np.sqrt(var), 1.)
    return mean.astype(np.float32), scale.astype(np.float32)


def interval_loss(error, group, weights):
    membership = group[None, :] == torch.arange(len(weights), device=group.device)[:, None]
    mse = (error.square() * membership).sum(1) / membership.sum(1)
    return (mse.sqrt() * weights).sum()


def _tensor(x, device):
    return torch.as_tensor(x, device=device, dtype=torch.float32)


def fit(train, val, name, condition, seed, cfg, device='cuda', capture=True, *,
        speed_order=SPEEDS, factory=build_model):
    """Test data are deliberately absent. Checkpoint by equal-speed validation MSE."""
    started = perf_counter()
    torch.manual_seed(seed)
    speeds = speed_order if condition == 'mixed' else training_speeds(condition)
    mlp = name == 'mlp'
    grouped = name == 'gtca' and condition == 'mixed'
    field = 'features' if mlp else 'x'
    total, every = cfg['updates'], cfg['validation_interval']
    if total < 1 or every < 1:
        raise ValueError('Invalid budget')
    q = cfg['target_scale_rad_s']
    sizes = [len(train[s]['y']) for s in speeds]
    draws = schedule(sizes, total, cfg['batch_size'], seed)
    schedule_hash = hashlib.sha256(draws.tobytes()).hexdigest()
    mean, scale = scaler(train, speeds, field)
    def tensors(pool):
        x = np.concatenate([pool[s][field] for s in speeds])
        y = np.concatenate([pool[s]['y'] for s in speeds])
        return (_tensor(x, device)-_tensor(mean, device))/_tensor(scale, device), _tensor(y, device)

    x, y = tensors(train)
    vx, vy = tensors(val)
    counts = [len(val[s]['y']) for s in speeds]
    group = torch.as_tensor(np.repeat(np.arange(len(sizes)), sizes), device=device)
    weights = _tensor(cfg['gtca_mixed_weights'], device)
    weights = weights / weights.sum()
    indices = torch.as_tensor(draws, device=device)
    channels = tuple(cfg.get('channels', FIVE))
    model = factory(name, channels).to(device)
    params = tuple(model.parameters())
    cuda = torch.device(device).type == 'cuda'
    graph_mode = cuda and capture and total > 3
    optimizer = torch.optim.Adam(params, lr=cfg['mlp_lr' if mlp else 'waveform_lr'],
                                 fused=cuda, capturable=graph_mode)
    step_tensor = torch.zeros(1, dtype=torch.long, device=device)
    loss_sum = torch.zeros((), device=device)
    def update():
        optimizer.zero_grad(set_to_none=True)
        idx = indices.index_select(0, step_tensor).squeeze(0)
        error = model(x.index_select(0, idx)).reshape(-1) - y.index_select(0, idx)/q
        loss = (interval_loss(error, group.index_select(0, idx), weights)
                if grouped else error.square().mean())
        loss.backward()
        if not mlp:
            nn.utils.clip_grad_norm_(params, cfg['waveform_gradient_clip'])
        optimizer.step()
        step_tensor.add_(1)
        loss_sum.add_(loss.detach())

    graph = torch.cuda.CUDAGraph() if graph_mode else None
    stream = torch.cuda.Stream() if graph_mode else None
    history, state, best_score, best_step = [], None, np.inf, None
    for i in range(total):
        if not graph_mode:
            update()
        elif i < 3:
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                update()
            torch.cuda.current_stream().wait_stream(stream)
        else:
            if i == 3:
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.graph(graph, stream=stream):
                    update()
            graph.replay()
        step = i+1
        if step % every and step != total:
            continue
        model.eval()
        with torch.no_grad():
            squared = (model(vx).reshape(-1)*q - vy).square()
            vals = torch.stack([loss_sum, *(v.mean() for v in squared.split(counts))]).cpu().numpy()
            loss_sum.zero_()
            if not np.isfinite(vals).all():
                raise FloatingPointError(f'Nonfinite loss at {step}')
            score = float(np.mean(vals[1:], dtype=np.float64))
            history.append([step, float(vals[0]) / ((i % every)+1), score, *vals[1:].tolist()])
            if score < best_score:
                best_score, best_step = score, step
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.train()
    if int(step_tensor.item()) != total:
        raise RuntimeError('CUDA replay missed an update')
    return dict(state_dict={k: v.cpu() for k, v in state.items()}, mean=torch.from_numpy(mean),
                scale=torch.from_numpy(scale), selected_step=best_step, validation_mse=best_score,
                history=history, model=name, channels=channels, condition=condition, seed=seed, steps=total,
                seconds=perf_counter()-started, schedule_sha256=schedule_hash,
                loss='interval_mean' if grouped else 'MSE', target_scale_rad_s=q)


@torch.no_grad()
def predict(saved, test, device='cuda', *, speed_order=SPEEDS, factory=build_model):
    model = factory(saved['model'], saved.get('channels', FIVE)).to(device)
    model.load_state_dict(saved['state_dict'])
    model.eval()
    field = 'features' if saved['model'] == 'mlp' else 'x'
    x = _tensor(np.concatenate([test[s][field] for s in speed_order]), device)
    z = (x - saved['mean'].to(device))/saved['scale'].to(device)
    prediction = (model(z).reshape(-1)*saved['target_scale_rad_s']).cpu().numpy()
    if not np.isfinite(prediction).all():
        raise FloatingPointError('Invalid test predictions')
    return dict(zip(speed_order, np.split(prediction, np.cumsum([len(test[s]['y']) for s in speed_order])[:-1])))


def scores(actual, prediction):
    y, pred = np.asarray(actual, dtype=float), np.asarray(prediction, dtype=float)
    if y.ndim != 1 or pred.shape != y.shape or np.var(y) <= 0:
        raise ValueError('Invalid test window pairing')
    error = pred-y
    rmse = float(np.sqrt(np.mean(error**2)))
    result = dict(rmse=rmse, nrmse=rmse/np.sqrt(np.mean(y**2)),
                  r2=1-np.mean(error**2)/y.var(), r=np.corrcoef(y, pred)[0, 1],
                  error_std=error.std(), windows=len(y))
    if not np.isfinite(list(result.values())).all():
        raise FloatingPointError('Nonfinite evaluation')
    return result
