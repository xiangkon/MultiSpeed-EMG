"""Training-only speed, cycle and trajectory objectives for RawSAT."""

import numpy as np
import torch

from .gtca_losses import GTCA_LOSSES, prepare_gtca_loss
from .trial_losses import prepare_trial_loss


STRUCTURED_LOSSES = (
    *GTCA_LOSSES,
    'relative_risk', 'slow_distillation', 'slow_amplitude', 'slow_bias', 'slow_ccc',
    'slow_direction', 'slow_cycle_mean', 'slow_cycle_cvar', 'slow_difference',
    'slow_displacement',
)


def sample_slow_snippets(draws, slow, pool, seed, snippets):
    """Replace the first Slow slots with fixed-length, within-cycle blocks."""
    count = snippets['count']
    length = snippets['windows']
    offsets = np.arange(length)
    possible = np.lib.stride_tricks.sliding_window_view(pool, length)
    step = snippets['stride_ms'] / 1000
    cycle = slow['cycle']
    same_cycle = np.all(cycle[possible] == cycle[possible[:, :1]], axis=1)
    contiguous = np.all(np.isclose(np.diff(slow['time'][possible], axis=1), step,
                                   rtol=0, atol=1e-7), axis=1)
    by_cycle = [p for group in np.unique(cycle[pool])
                if len(p := possible[same_cycle & contiguous & (cycle[possible[:, 0]] == group)])]
    if len(by_cycle) < count:
        raise ValueError(f'Need {count} Slow cycles with {length} consecutive training windows')
    rng = np.random.default_rng(np.random.SeedSequence([seed, 173]))
    choices = np.stack([rng.choice(len(by_cycle), size=count, replace=False) for _ in draws])
    starts = np.empty(choices.shape, dtype=np.int64)
    for group, eligible in enumerate(by_cycle):
        selected = choices == group
        starts[selected] = rng.choice(eligible[:, 0], size=int(selected.sum()), replace=True)
    result = draws.copy()
    result[:, :count*length] = (starts[..., None] + offsets).reshape(len(draws), -1)
    return result


@torch.no_grad()
def prepare_structured_loss(spec, model, x, y, train, pools, speeds, q, reference):
    name = spec['name']
    if name in GTCA_LOSSES:
        return prepare_gtca_loss(spec, y, train, pools, speeds, q)
    base, metadata = prepare_trial_loss(
        {'name': 'scale_normalized_mse', 'alpha': spec['alpha'],
         'rms_floor_rad_s': spec['rms_floor_rad_s']}, model, x, y, train, pools, speeds, q, None)
    metadata.update(spec)
    slow_size = len(train['slow']['y'])
    slow_weight = metadata['normalized_trial_weights']['slow']
    target = y / q
    slow_rms_squared = target[:slow_size].square().mean()
    teacher = None
    risk_scale = None
    group_ids = None
    speed_ids = None
    cycles = None
    cycle_ids = None
    if name in ('slow_distillation', 'relative_risk'):
        initial = {key: value.clone() for key, value in model.state_dict().items()}
        model.load_state_dict(reference)
        model.eval()
        selected = x[:slow_size] if name == 'slow_distillation' else x
        prediction = torch.cat([model(batch).flatten() for batch in selected.split(256)]) / q
        model.load_state_dict(initial)
        model.train()
        if name == 'slow_distillation':
            teacher = torch.cat((prediction, torch.zeros_like(target[slow_size:])))
        else:
            lengths = [len(train[s]['y']) for s in speeds]
            offsets = np.r_[0, np.cumsum(lengths)[:-1]]
            risk_scale = torch.stack([(prediction[idx]-target[idx]).square().mean()
                                      for s, offset in zip(speeds, offsets)
                                      if (idx := pools[s]+offset).size])
            metadata['reference_training_mse_rad_s_squared'] = dict(zip(speeds, (risk_scale*q*q).tolist()))
            risk_scale = risk_scale.clamp_min((spec['reference_rmse_floor_rad_s']/q)**2)
            speed_ids = torch.as_tensor(np.repeat(np.arange(3), lengths), device=y.device)
            group_ids = torch.arange(3, device=y.device)[:, None]
    if name in ('slow_cycle_mean', 'slow_cycle_cvar'):
        _, slow_cycles = np.unique(train['slow']['cycle'], return_inverse=True)
        cycles = torch.as_tensor(
            np.r_[slow_cycles, np.full(len(y)-slow_size, -1, dtype=np.int64)], device=y.device)
        cycle_ids = torch.arange(slow_cycles.max()+1, device=y.device)[:, None]

    def objective(error, indices):
        squared = error.square()
        loss = base(squared, indices)
        slow = (indices < slow_size).to(error.dtype)
        average = slow / slow.sum()
        slow_mse = (average*squared).sum()
        observed = target[indices]
        if name == 'relative_risk':
            membership = (speed_ids[indices] == group_ids).to(error.dtype)
            means = (membership*squared).sum(dim=1) / membership.sum(dim=1)
            temperature = spec['temperature']
            extra = temperature*torch.logsumexp((means / risk_scale - 1)/temperature, dim=0)
        elif name == 'slow_distillation':
            extra = slow_weight*((average*(observed + error - teacher[indices]).square()).sum() - slow_mse)
        elif name == 'slow_bias':
            extra = slow_weight*(average*error).sum().square()
        elif name in ('slow_amplitude', 'slow_ccc'):
            centered = observed - (average*observed).sum()
            variance = (average*centered.square()).sum()
            covariance_error = (average*centered*error).sum()
            floor = (spec['scale_floor_rad_s']/q)**2
            if name == 'slow_amplitude':
                extra = slow_weight*slow_rms_squared*(covariance_error / variance.clamp_min(floor)).square()
            else:
                predicted = observed + error
                prediction_variance = (average*(predicted - (average*predicted).sum()).square()).sum()
                ccc = 2*(variance + covariance_error) / (
                    variance + prediction_variance + (average*error).sum().square()).clamp_min(floor)
                extra = slow_weight*slow_rms_squared*(1-ccc)
        elif name == 'slow_direction':
            threshold = spec['near_zero_rad_s'] / q
            active = slow * (observed.abs() > threshold)
            directions = torch.stack((active*(observed > 0), active*(observed < 0)))
            count = directions.sum(dim=1)
            means = (directions*squared).sum(dim=1) / count.clamp_min(1)
            active_mse = (active*squared).sum() / active.sum().clamp_min(1)
            extra = slow_weight*(active.sum()/slow.sum())*(means.sum()/(count > 0).sum().clamp_min(1)-active_mse)
        elif name in ('slow_cycle_mean', 'slow_cycle_cvar'):
            membership = (cycles[indices] == cycle_ids).to(error.dtype)
            count = membership.sum(dim=1)
            present = count > 0
            means = (membership*squared).sum(dim=1) / count.clamp_min(1)
            if name == 'slow_cycle_mean':
                extra = slow_weight*(means.sum()/present.sum()-slow_mse)
            else:
                ordered = means.masked_fill(~present, -1).sort(descending=True).values
                top = (present.sum()*spec['tail_fraction']).ceil().clamp_min(1)
                mask = torch.arange(len(means), device=y.device) < top
                extra = slow_weight*ordered.masked_fill(~mask, 0).sum()/top
        else:
            count, length = spec['snippets']['count'], spec['snippets']['windows']
            segments = error[:count*length].reshape(count, length)
            if name == 'slow_difference':
                extra = slow_weight*segments.diff(dim=1).square().mean()
            else:
                # Trapezoidal angle error divided by duration has velocity units.
                displacement = (segments[:, 1:] + segments[:, :-1]).mean(dim=1) / 2
                extra = slow_weight*displacement.square().mean()
        return loss + spec['coefficient']*extra

    return objective, metadata
